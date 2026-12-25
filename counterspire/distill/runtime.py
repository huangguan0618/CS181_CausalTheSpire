"""Adapter for the SpireNet v2.2 single-seat public-observation host."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess


GAME_VERSION = "v0.115.0"
GAME_SHA256 = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
BUNDLE_SHA256 = "8032728c0cbe221caa4208aabb7773d76cced0a9ad1981beb87661beae56cf3f"
SPIRENET_COMMIT = "192d5c650e8156481db515c67fc5fa182e6c7a13"
GAME_SEED_LIMIT = len("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") ** 12


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_game(game_dir):
    game_dir = Path(game_dir)
    required = ("sts2.dll", "release_info.json", "fair-localization-eng.json")
    missing = [name for name in required if not (game_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"prepare {GAME_VERSION} into {game_dir}: missing {', '.join(missing)}")
    version = json.loads((game_dir / "release_info.json").read_text())["version"]
    if version != GAME_VERSION or sha256(game_dir / "sts2.dll") != GAME_SHA256:
        raise ValueError(f"SpireNet v2.2 requires the pinned {GAME_VERSION} DLL; found {version}")
    if sha256(game_dir / "fair-localization-eng.json") != BUNDLE_SHA256:
        raise ValueError(f"localization bundle hash differs from the pinned {GAME_VERSION} bundle")


def prepare_removal_ratings(repo, host_config, output):
    from spire.host import real_host_spec
    from spire.removal import RemovalRule
    from spire.vocab import Vocab
    from spire.vocab_migration import assert_append_only_vocab

    old_vocab = Vocab(json.loads(subprocess.check_output(
        ["git", "-C", str(repo), "show", "v2.2:host/vocab/vocab.json"])))
    new_vocab = Vocab.load(real_host_spec(host_config).vocab)
    assert_append_only_vocab(old_vocab, new_vocab)
    ratings = json.loads((repo / "py/configs/removal-ratings.json").read_text())
    RemovalRule(old_vocab, ratings)
    ratings.update(vocab_hash=new_vocab.hash, game_version=new_vocab.game_version)
    RemovalRule(new_vocab, ratings)
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(ratings, stream, indent=2)


def migrate_checkpoint(repo, source, output, host_config, *, source_tag, ratings):
    from spire.host import real_host_spec
    from spire.vocab_migration import migrate_checkpoint_vocab

    spec = real_host_spec(host_config)
    old_vocab = subprocess.check_output(["git", "-C", str(repo), "show", f"{source_tag}:host/vocab/vocab.json"])
    # Use the upstream implementation's exact layout/shape checks and metadata migration.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temporary:
        old_path = Path(temporary) / "vocab.json"
        old_path.write_bytes(old_vocab)
        return migrate_checkpoint_vocab(
            source, output, old_vocab_path=old_path, new_vocab_path=spec.vocab,
            new_catalog_path=spec.catalog,
            removal_ratings_path=ratings, basename_paths=False,
        )


@dataclass
class Policy:
    net: object
    tokenizer: object
    removal: object
    device: str

    def batch(self, samples):
        from spire.tokenize import batch_to

        return batch_to(self.tokenizer.collate(samples), self.device)


def _card_action_key(frame, index):
    from spire.schema import Calc6HandFlag, CardCol, Table, VarCol

    card = frame.table(Table.CARDS)[index]
    calc6_flags = sum(Calc6HandFlag)
    # CHOICE rows describe the selectable card/class, including its position, count
    # and picks. LINK_ROW and VAR_OFF address the host's own observation tables.
    identity = tuple(int(card[col]) & ~calc6_flags if col == CardCol.HAND_FLAGS else int(card[col])
                     for col in CardCol if col not in (CardCol.VAR_OFF, CardCol.VAR_CNT, CardCol.LINK_ROW))
    offset, count = int(card[CardCol.VAR_OFF]), int(card[CardCol.VAR_CNT])
    # The neutral VARS rows distinguish otherwise identical pile selection classes.
    # Per-target previews can be enabled independently for the two hosts.
    values = tuple(tuple(row[VarCol.VAR_ID:]) for row in frame.table(Table.VARS)[offset:offset + count]
                   if row[VarCol.TARGET_ROW] == -1)
    return identity, values


def _action_differences(left, right, a, b):
    from spire.schema import ActionCol, OptionCol, OptionFlag, OptionKind, PotionCol, RelicCol, Table

    shared = min(len(a), len(b))
    changed = a[:shared] != b[:shared]
    sources = a[:shared, ActionCol.SRC_TABLE]
    same_source_table = sources == b[:shared, ActionCol.SRC_TABLE]
    card_sources = same_source_table & (sources == Table.CARDS)
    # Only CARDS is reindexed by the active representation flags. The driver still
    # consumes the original index in the ordered ACTIONS list on both hosts.
    changed[card_sources, ActionCol.SRC_ROW] = False
    rows, cols = changed.nonzero()
    differences = []
    if len(rows):
        row, col = int(rows[0]), int(cols[0])
        differences.append(f"actions[{row},{col}] ({ActionCol(col).name}) student={a[row, col]} teacher={b[row, col]}")
    if len(a) != len(b):
        tail = a if len(a) > len(b) else b
        side = "student" if len(a) > len(b) else "teacher"
        differences.append(f"actions[{shared}] exists only on {side}: {tail[shared].tolist()}")
    if differences:
        return differences

    # The same numeric reference can also point to different entities. Check a source
    # once per frame pair even if a card or potion yields several targeted actions.
    checked = set()
    for row, (x, y) in enumerate(zip(a, b)):
        table = int(x[ActionCol.SRC_TABLE])
        src, peer = int(x[ActionCol.SRC_ROW]), int(y[ActionCol.SRC_ROW])
        key = (table, src, peer)
        if table == -1 or key in checked:
            continue
        checked.add(key)
        left_table, right_table = left.table(table), right.table(table)
        valid = 0 <= src < len(left_table) and 0 <= peer < len(right_table)
        detail = ""
        if valid:
            first, second = left_table[src], right_table[peer]
            if table == Table.CARDS:
                left_key, right_key = _card_action_key(left, src), _card_action_key(right, peer)
                equal = left_key == right_key
                if left_key[1] != right_key[1]:
                    detail = f" neutral VARS student={left_key[1]} teacher={right_key[1]}"
            elif table == Table.OPTIONS:
                # Shop LOCKED is a Calc6 display flag; the ordered legal actions are
                # checked above. Follow the option's primary offer reference as well.
                columns = (OptionCol.KIND, OptionCol.SEAT, OptionCol.POS, OptionCol.KEY_ID,
                           OptionCol.PRICE, OptionCol.AMOUNT, OptionCol.GROUP, OptionCol.REF_TABLE)
                equal = (first[list(columns)] == second[list(columns)]).all()
                ref = int(first[OptionCol.REF_TABLE])
                flags = int(first[OptionCol.FLAGS]) ^ int(second[OptionCol.FLAGS])
                if first[OptionCol.KIND] == OptionKind.SHOP_ENTRY and ref == Table.POTIONS:
                    flags &= ~int(OptionFlag.LOCKED)
                equal = equal and flags == 0
                if equal and ref >= 0:
                    i, j = int(first[OptionCol.REF_ROW]), int(second[OptionCol.REF_ROW])
                    lref, rref = left.table(ref), right.table(ref)
                    equal = 0 <= i < len(lref) and 0 <= j < len(rref)
                    if equal and ref == Table.CARDS:
                        equal = _card_action_key(left, i) == _card_action_key(right, j)
                    elif equal:
                        id_col = {Table.RELICS: RelicCol.RELIC_ID, Table.POTIONS: PotionCol.POTION_ID}[ref]
                        equal = lref[i, id_col] == rref[j, id_col]
            else:
                end = PotionCol.VAR_OFF if table == Table.POTIONS else len(first)
                equal = (first[:end] == second[:end]).all()
            if equal:
                continue
        name = Table(table).name
        return [f"actions[{row}] {name} source differs at student row {src} and teacher row {peer}: "
                f"student={left_table[src].tolist() if 0 <= src < len(left_table) else 'out of bounds'} "
                f"teacher={right_table[peer].tolist() if 0 <= peer < len(right_table) else 'out of bounds'}{detail}"]
    return []


def _frame_fingerprint(payload):
    from spire.schema import H, WORD

    data = bytearray(payload)
    for index in (H.EPISODE_ID, H.HOST_US):
        struct.pack_into("<i", data, WORD * index, 0)
    return hashlib.sha256(data).hexdigest()


def _restore_trial_entrant(frame, expected, vocab):
    from spire.proto import fnv1a32, parse_frame
    from spire.schema import DIR_OFFSET, DIR_STRIDE, G, Kind, OptionCol, OptionKind, Table, VarCol, VarFlag, WORD

    if frame.kind != Kind.EVENT or frame.gvals[G.EVENT_ID] != vocab.id("event", "TRIAL"):
        return None
    entrant_id = vocab.id("var_name", "EntrantNumber")
    if entrant_id <= 1:
        return None
    options = frame.table(Table.OPTIONS)
    offsets = []
    number = None
    values = frame.table(Table.VARS)
    start = int(frame.directory[Table.VARS, 3])
    for i, row in enumerate(values):
        if (row[VarCol.OWNER_TABLE] != Table.OPTIONS or row[VarCol.VAR_ID] != entrant_id
                or row[VarCol.TARGET_ROW] != -1 or row[VarCol.FLAGS] != VarFlag.LOCSTRING):
            continue
        owner = int(row[VarCol.OWNER_ROW])
        if not 0 <= owner < len(options) or options[owner, OptionCol.KIND] != OptionKind.EVENT_OPTION:
            return None
        shown, base, enchanted = (int(row[col]) for col in (VarCol.SHOWN, VarCol.BASE, VarCol.ENCHANTED))
        if shown != base or shown != enchanted or not 101 <= shown < 999 or (number is not None and shown != number):
            return None
        number = shown
        offsets.append(start + WORD * (i * len(VarCol) + VarCol.SHOWN))
    if not offsets:
        return None

    # Trial.CalculateVars uses the unseeded Rng.Chaotic.NextInt(101, 999) for
    # display text. Recover the collected number via the original whole-frame hash.
    # Updating its table checksum keeps the rest of the wire payload verifiable.
    data = bytearray(frame.payload)
    end = start + values.nbytes
    checksum = DIR_OFFSET + WORD * (DIR_STRIDE * Table.VARS + 4)
    for candidate in range(101, 999):
        for offset in offsets:
            struct.pack_into("<iii", data, offset, candidate, candidate, candidate)
        struct.pack_into("<I", data, checksum, fnv1a32(memoryview(data)[start:end]))
        if _frame_fingerprint(data) == expected:
            return parse_frame(bytes(data), verify_hashes=True)
    return None


def _resize_power_amount(frame, power_row, var_row, amount_row):
    """Toggle a trailing Amount row and update the wire offsets and checksums."""
    from spire.proto import fnv1a32
    from spire.schema import COLUMNS, DIR_OFFSET, DIR_STRIDE, H, N_TABLES, PowerCol, SLICES, Table, VarCol, WORD

    data = bytearray(frame.payload)
    width = len(VarCol) * WORD
    delta = width if amount_row is not None else -width
    changed = {Table.VARS}
    var_start = int(frame.directory[Table.VARS, 3])
    pos = var_start + var_row * width
    for spec in SLICES:
        if spec.child != Table.VARS:
            continue
        table, off, count = spec.owner, spec.off_col, spec.cnt_col
        span = len(COLUMNS[table]) * WORD
        start = int(frame.directory[table, 3])
        for index, row in enumerate(frame.table(table)):
            address = start + index * span
            if table == Table.POWERS and index == power_row:
                struct.pack_into("<i", data, address + PowerCol.VAR_CNT * WORD, int(row[count]) + delta // width)
                changed.add(table)
            elif row[off] >= var_row:
                struct.pack_into("<i", data, address + off * WORD, int(row[off]) + delta // width)
                changed.add(table)

    trailer = max(int(off + count * cols * WORD) for _, count, cols, off, _ in frame.directory)
    while trailer < len(data):
        _, count, cols, off, _ = struct.unpack_from("<5i", data, trailer)
        struct.pack_into("<i", data, trailer + 3 * WORD, off + delta)
        trailer = off + count * cols * WORD
    if amount_row is None:
        del data[pos:pos + width]
    else:
        data[pos:pos] = struct.pack("<8i", *amount_row)
    struct.pack_into("<i", data, H.FRAME_BYTES * WORD, len(data))
    for table in range(N_TABLES):
        entry = DIR_OFFSET + table * DIR_STRIDE * WORD
        _, count, cols, start, _ = struct.unpack_from("<5i", data, entry)
        if table == Table.VARS:
            count += delta // width
            struct.pack_into("<i", data, entry + WORD, count)
        elif table > Table.VARS:
            start += delta
            struct.pack_into("<i", data, entry + 3 * WORD, start)
        if table in changed:
            checksum = fnv1a32(memoryview(data)[start:start + count * cols * WORD])
            struct.pack_into("<I", data, entry + 4 * WORD, checksum)
    return bytes(data)


def _restore_shrink_amount(frame, expected, vocab):
    from spire.proto import parse_frame
    from spire.schema import G, PowerCol, Table

    shrink_id, amount_id = vocab.id("power", "SHRINK_POWER"), vocab.id("var_name", "Amount")
    damage_id = vocab.id("var_name", "DamageDecrease")
    counter_id = vocab.id("enum:PowerStackType", "Counter")
    single_id = vocab.id("enum:PowerStackType", "Single")
    if not frame.gvals[G.IN_COMBAT] or min(shrink_id, amount_id, damage_id, counter_id, single_id) <= 1:
        return None
    values = frame.table(Table.VARS)
    candidates = []
    for index, power in enumerate(frame.table(Table.POWERS)):
        if power[PowerCol.POWER_ID] != shrink_id:
            continue
        start, count = int(power[PowerCol.VAR_OFF]), int(power[PowerCol.VAR_CNT])
        # The pinned template emits DamageDecrease followed by optional Amount.
        if start < 0 or count not in (1, 2) or start + count > len(values):
            return None
        if tuple(values[start]) != (Table.POWERS, index, -1, damage_id, 30, 30, 30, 0):
            return None
        # The public icon is zero for infinite (-1) Shrink. Finite Shrink exposes
        # its exact count on the icon, so either representation is unambiguous.
        icon = int(power[PowerCol.AMOUNT])
        stack = power[PowerCol.STACK_TYPE]
        if stack == counter_id and icon > 0:
            amount = icon
        elif stack == single_id and icon == 0:
            amount = -1
        else:
            return None
        printed = (Table.POWERS, index, -1, amount_id, amount, amount, amount, 0)
        if count == 2 and tuple(values[start + 1]) != printed:
            return None
        candidates.append((index, start + 1, printed, count == 2))
    # The old per-model cache applied one choice to all Shrink instances.
    for include in (False, True):
        repaired = frame
        for index, row, printed, present in reversed(candidates):
            if present != include:
                payload = _resize_power_amount(repaired, index, row, printed if include else None)
                repaired = parse_frame(payload, verify_hashes=True)
        if repaired is not frame and _frame_fingerprint(repaired.payload) == expected:
            return repaired
    return None


class Session:
    def __init__(self, host, frame, policy, start_teacher=None, *, seed=None):
        from spire.cycle import CycleBan
        from spire.history import PublicHistory

        self.host, self.frame = host, frame
        self.tokenizer = policy.tokenizer
        cfg = self.tokenizer.config
        self.history = PublicHistory(self.tokenizer.width) if cfg.public_history else None
        self.cycle = None
        if cfg.cycle_ban:
            self.cycle = CycleBan(self.tokenizer.vocab, commit_select=cfg.commit_select, removal=policy.removal,
                                  mode=cfg.rules_mode,
                                  mask_dominated_potion_discard=cfg.mask_dominated_potion_discard,
                                  mask_reward_relic_before_card=cfg.mask_reward_relic_before_card)
        self._encoded = None
        self._teacher = None
        self._start_teacher = start_teacher
        self.seed = seed
        self._prefix = []

    @property
    def done(self):
        return self.frame.is_terminal

    @property
    def position(self):
        from spire.schema import G

        return {"floor": int(self.frame.gvals[G.TOTAL_FLOOR]), "act_index": int(self.frame.gvals[G.ACT_INDEX])}

    def fingerprint(self):
        return _frame_fingerprint(self.frame.payload)

    def restore_replay_frame(self, expected):
        vocab = self.tokenizer.vocab
        frame = (_restore_trial_entrant(self.frame, expected, vocab)
                 or _restore_shrink_amount(self.frame, expected, vocab))
        if frame is None:
            return False
        self.frame = frame
        return True

    def sample(self, policy):
        if policy.tokenizer is not self.tokenizer:
            raise ValueError("policy does not match the session tokenizer")
        return self._encode()

    def _encode(self):
        if self._encoded is None:
            self._encoded = self.tokenizer.encode(self.frame)
            if self.history is not None:
                self._encoded.history[:] = self.history.observe(self.frame)
            if self.cycle is not None:
                self.cycle.observe(self.frame, self._encoded)
        return self._encoded

    def _check_alignment(self):
        from spire.schema import COLUMNS, G, Table

        left, right = self.frame, self._teacher.frame
        fields = ("msg_type", "step_id", "result", "is_terminal", "auto_steps", "n_actions")
        differences = [
            f"{name} student={getattr(left, name)} teacher={getattr(right, name)}"
            for name in fields if getattr(left, name) != getattr(right, name)
        ]
        differences.extend(
            f"gvals.{key.name} student={left.gvals[key]} teacher={right.gvals[key]}"
            # The host exposes Act Dominion only with CALC5_TRUTH.
            for key in G if key not in (G.ACT_DOMINION, G.ACT_DOMINION_FLAGS)
            and left.gvals[key] != right.gvals[key]
        )
        a, b = left.actions, right.actions
        if a.shape != b.shape:
            differences.append(f"actions.shape student={a.shape} teacher={b.shape}")
        if a.shape[1] == b.shape[1]:
            differences.extend(_action_differences(left, right, a, b))
        # CREATURES is encoded in driver order and backs all TGT_ROW references.
        for table in (Table.SEATS, Table.CREATURES):
            x, y = left.table(table), right.table(table)
            if x.shape != y.shape:
                differences.append(f"{table.name}.shape student={x.shape} teacher={y.shape}")
            else:
                rows, cols = (x != y).nonzero()
                if len(rows):
                    row, col = int(rows[0]), int(cols[0])
                    differences.append(f"{table.name}[{row},{col}] ({COLUMNS[table](col).name}) "
                                       f"student={x[row, col]} teacher={y[row, col]}")
        if differences:
            raise RuntimeError(f"student and teacher game/action rows drifted at decision {left.step_id} "
                               f"(seed {self.seed}): " + "; ".join(differences))

    def policy_outputs(self, policy):
        import torch

        if policy.tokenizer is not self.tokenizer and self._start_teacher is not None:
            if self._teacher is None:
                self._teacher = self._start_teacher()
                for action in self._prefix:
                    self._teacher.step(action)
                self._prefix.clear()
            self._check_alignment()
            return self._teacher.policy_outputs(policy)
        with torch.no_grad():
            return policy.net(policy.batch([self.sample(policy)]))

    def logits(self, policy):
        graph = getattr(policy, "audit_graph", None)
        if graph is not None:
            from .vector import _batch
            logits = _batch(policy, [self.sample(policy)], replay=graph)[0][0]
        else:
            logits = self.policy_outputs(policy)["logits"][0, :self.frame.n_actions]
        return [None if score == float("-inf") else score for score in logits.tolist()]

    def step(self, action):
        if self._teacher is not None:
            self._check_alignment()
            self._teacher.step(action)
        elif self._start_teacher is not None:
            self._prefix.append(action)
        if self.history is not None or self.cycle is not None:
            sample = self._encode()
            if self.history is not None:
                self.history.record(self.frame, sample, action)
            if self.cycle is not None:
                # The tracker observes the actual host-legal action even when another policy chose it.
                if action in self.cycle.active_bans:
                    self.cycle.active_bans = tuple(row for row in self.cycle.active_bans if row != action)
                self.cycle.record(self.frame, action)
        self.frame = self.host.step(action)
        self._encoded = None
        if self._teacher is not None and (self.done or self._teacher.done):
            self._check_alignment()

    def outcome(self, *, allow_cap_timeout=False):
        from spire.schema import G, TerminalReason

        reason = self.frame.gvals[G.TERMINAL_REASON]
        if self.done and reason in (TerminalReason.WIN, TerminalReason.DEATH):
            return {"win": reason == TerminalReason.WIN, "floor": self.frame.gvals[G.TOTAL_FLOOR], "cap_timeout": False}
        if allow_cap_timeout and self.done and reason in (TerminalReason.DECISION_CAP, TerminalReason.COMBAT_TURN_CAP):
            return {"win": False, "floor": self.frame.gvals[G.TOTAL_FLOOR], "cap_timeout": True}
        raise RuntimeError(f"run lacks a natural terminal result (reason {reason})")


def configure_worker(device):
    import torch

    torch.set_num_threads(1)
    if device.startswith("cuda:"):
        torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)


def check_same_observation(student_extra, teacher_extra, student_flags, teacher_flags, width_fields):
    for key in ("tokenizer", "vocab_hash", "catalog_hash", "game_version"):
        if student_extra[key] != teacher_extra[key]:
            raise ValueError(f"same-observation checkpoint mismatch: {key}")
    student_model, teacher_model = (extra["model_config"] for extra in (student_extra, teacher_extra))
    if ({k: v for k, v in student_model.items() if k not in width_fields}
            != {k: v for k, v in teacher_model.items() if k not in width_fields}):
        raise ValueError("same-observation model features differ")
    if student_flags != teacher_flags:
        raise ValueError("same-observation host flags differ")


class SpireRuntime:
    same_observation = False

    def __init__(self, repo, host_config, game_dir, character, ascension, student, teacher, device, log_dir, ratings,
                 *, same_observation=False):
        check_game(game_dir)
        from spire.actor import parse_lineup
        from spire.evalpanel import load_policy_net
        from spire.host import HostConfig, real_host_spec
        from spire.removal import load_rule
        from spire.schema import ResetFlag, reset_flags_for

        repo = Path(repo).resolve()
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if head != SPIRENET_COMMIT:
            raise ValueError(f"expected SpireNet v2.2 commit {SPIRENET_COMMIT}, found {head}")
        spec = real_host_spec(host_config)
        if spec.missing():
            raise FileNotFoundError(", ".join(spec.missing()))
        game_dir = Path(game_dir).resolve()
        os.environ["SPIREHOST_GAME_DIR"] = str(game_dir)
        os.environ["SPIREHOST_LOCALIZATION"] = str(game_dir / "fair-localization-eng.json")

        def load(path):
            net, tok, _, extra = load_policy_net(path, device=device, vocab_path=spec.vocab, catalog_path=spec.catalog)
            cfg = tok.config
            removal = load_rule(tok.vocab, ratings) if cfg.removal_rule else None
            flags = reset_flags_for(cfg.forecast, calc=cfg.calc, map_in_combat=cfg.route_summary,
                                    known_draw_positions=cfg.known_draw_positions, structured_obs=cfg.structured_obs,
                                    public_inputs_v2=cfg.public_inputs_v2)
            return Policy(net, tok, removal, device), extra, flags | int(extra.get("actor_reset_flags") or 0)

        self.student, self.student_extra, student_flags = load(student)
        self.teacher, teacher_extra, teacher_flags = load(teacher)
        self.character, self.ascension = character, ascension
        self.characters = parse_lineup(character, self.student.tokenizer.vocab)
        public_mask = ~int(ResetFlag.HIDDEN | ResetFlag.ELIDE_UNCHANGED)
        self.flags, self.teacher_flags = student_flags & public_mask, teacher_flags & public_mask
        env = {**os.environ, **(spec.env or {}), "SPIREHOST_GAME_DIR": str(game_dir),
               "SPIREHOST_LOCALIZATION": os.environ["SPIREHOST_LOCALIZATION"]}
        # PUBLIC_INPUTS_V2 also changes driver behavior: it defers automatic gold claims
        # when a reward includes a gold-modifying relic. Keep the v1.1 student's reward
        # rules on both hosts so the same action index advances the same game state.
        self.same_observation = same_observation
        if same_observation:
            from .sameobs import STUDENT_WIDTHS

            check_same_observation(self.student_extra, teacher_extra, self.flags, self.teacher_flags, STUDENT_WIDTHS)
            self.teacher = replace(self.teacher, tokenizer=self.student.tokenizer, removal=self.student.removal)
            env.pop("SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX", None)
        else:
            env["SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX"] = "1"
        self.host_config = HostConfig(command=spec.command, env=env, max_restarts=0,
                                      log_path=str(Path(log_dir) / "host.stderr.log"),
                                      expected_hashes=(self.student_extra["vocab_hash"], self.student_extra["catalog_hash"]))
        self._hosts = {}
        self._session_open = False
        self.provenance = {"commit": head, "game": GAME_VERSION, "game_sha256": GAME_SHA256,
                           "student_sha256": sha256(student), "teacher_sha256": sha256(teacher),
                           "vocab_hash": self.student_extra["vocab_hash"],
                           "catalog_hash": self.student_extra["catalog_hash"], "reset_flags": self.flags,
                           "teacher_reset_flags": self.teacher_flags,
                           "removal_ratings_sha256": sha256(ratings), "host_command": list(spec.command)}

    def _reset_host(self, seed, *, is_teacher):
        from spire.host import HostError, HostProcess

        flags = self.teacher_flags if is_teacher else self.flags
        key = (is_teacher, flags)
        host = self._hosts.get(key)
        config = self.host_config
        if is_teacher:
            config = replace(config, log_path=str(Path(config.log_path).with_name("teacher.stderr.log")))

        if host is not None:
            if host.alive:
                try:
                    return host, host.reset(seed, self.characters, self.ascension, flags=flags)
                except HostError:
                    if host.alive:
                        raise
            del self._hosts[key]
            host.close()
        host = self._hosts[key] = HostProcess(config)
        return host, host.reset(seed, self.characters, self.ascension, flags=flags)

    def close(self):
        with ExitStack() as stack:
            for host in self._hosts.values():
                stack.callback(host.close)
            self._hosts.clear()

    @contextmanager
    def open(self, seed):
        if not 0 <= seed < GAME_SEED_LIMIT:
            raise ValueError(f"seed must be smaller than {GAME_SEED_LIMIT} for the host seed codec")
        if self._session_open:
            raise RuntimeError("runtime already has an active session")
        self._session_open = True
        try:
            host, frame = self._reset_host(seed, is_teacher=False)

            def start_teacher():
                peer, observation = self._reset_host(seed, is_teacher=True)
                return Session(peer, observation, self.teacher, seed=seed)

            yield Session(host, frame, self.student, None if self.same_observation else start_teacher, seed=seed)
        finally:
            self._session_open = False

    def load_arm(self, path):
        import torch

        net = deepcopy(self.student.net)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["ema"])
        return self.with_net(net)

    def with_net(self, net):
        return replace(self.student, net=net)
