from __future__ import annotations

import argparse
import hashlib
import logging
import shlex
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def _read_ndx(filename: str) -> dict[str, list[int]]:
    # TODO: confirm whether MDAnalysis has a built-in reader for this format
    # now, and replace this with it if so.
    groups: dict[str, list[int]] = {}
    with open(filename) as f:
        group_name = None
        for line in f:
            line = line[:line.find(";")].strip()
            if line.startswith('['):
                group_name = line[1:-1].strip()
                groups[group_name] = []
            elif group_name is not None:
                groups[group_name].extend(map(int, line.split()))
    return groups


def default_replay_name(out_dir: str | None) -> str:
    ts = datetime.now().strftime("%Y_%m_%d_%H_%M")
    name = f"{ts}_calm_replay.log"
    if out_dir:
        return str(Path(out_dir) / name)
    return name

def clear_output_directory(out_dir: str) -> None:
    """Remove every existing .npy file from `out_dir` and its `raw_sft/` subdirectory, for -c/--clear.

    `out_dir`'s own top level holds the consolidated output (Amn.npy,
    qmn.npy, dimensions.npy, holemask.npy, ...); `raw_sft/` holds the
    per-frame files `calc_fourier` builds them from (see
    core/fourier_build.py's `_one_frame`). Both need clearing together: a
    per-frame file left behind in `raw_sft/` from an earlier run with
    different settings (e.g. --Remove-TMD on for only a few frames before
    being interrupted) silently persists into a later, differently-scoped
    rebuild that reuses the same `out_dir` without --clear touching it -
    `SFT.build` (core/fourier_sft.py) has no way to tell such a stray file
    apart from a genuine one, and loads it anyway.
    """
    for directory in (Path(out_dir), Path(out_dir) / "raw_sft"):
        if not directory.is_dir():
            continue
        for file_path in directory.glob("*.npy"):
            try:
                file_path.unlink()
            except OSError as e:
                print(f"Error deleting {file_path}: {e}")


def none_or_int(x: str) -> int | None:
    # Enables faithful round-trip for --Until None
    return None if x.lower() == "none" else int(x)


def lipids_species_token(x: str) -> str:
    """Validate one '--lipids' token's format: a bare resname, or 'RESNAME:NAME1,NAME2,...' giving that
    species' own headgroup atom(s) explicitly instead of the automatic bond-graph detection. Returns
    it unchanged.

    Returning the input string itself, rather than a parsed tuple, keeps
    this a plain str-typed argument for write_replay_file's generic
    multi-value handling (str(x) round-trips a string as itself); the real
    RESNAME/NAME1,NAME2 split happens downstream in
    core/headgroup.py's _parse_lipids_argument.
    """
    resname, sep, names = x.partition(":")
    if not resname:
        raise argparse.ArgumentTypeError(
            f"'{x}' is not a valid --lipids token (RESNAME or RESNAME:NAME1,NAME2,...)"
        )
    if sep and (not names or any(not n for n in names.split(","))):
        raise argparse.ArgumentTypeError(
            f"'{x}' is not RESNAME:NAME1,NAME2,... (e.g. POPC:PO4 or TCL1:PO41,PO42)"
        )
    return x


_SHA256_MAX_BYTES = 64 * 2 ** 20  # 64 MiB


def _sha256_of_file(path: str, chunk_size: int = 2 ** 20, max_bytes: int = _SHA256_MAX_BYTES) -> str:
    """SHA-256 hex digest of the first `max_bytes` of the file at `path`, or the whole file if it's smaller.

    Trajectories can be large enough that hashing the whole file measurably
    slows down every replay; the replay checksum only needs to catch the
    common case of a file being swapped or re-generated; hashing a bounded
    prefix is bounded in time and still does. Read in chunks to bound memory
    use for large trajectories.
    """
    digest = hashlib.sha256()
    remaining = max_bytes
    with open(path, "rb") as f:
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def load_replay_args(path: str) -> list[str]:
    argv: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        argv.extend(shlex.split(s))
    return argv

def write_replay_file(path: str, parser: argparse.ArgumentParser, ns: argparse.Namespace) -> None:
    """Write a re-runnable replay file encoding the full effective configuration, including defaults.

    Lines starting with '#' are comments. A BooleanOptionalAction flag is
    written as an explicit --foo or --no-foo. A plain store_true/store_false
    flag that is False is written as a commented line, since False cannot
    be expressed on the CLI without a --no-* form.
    """
    out = []
    out.append("# Replay file generated by CALM")
    out.append("# Non-comment lines are parsed as CLI tokens (shlex.split).")
    out.append("")
    out.append(f"# Generated: {datetime.now().isoformat(timespec='seconds')}")
    out.append(f"# Working directory: {Path.cwd()}")

    # Records what the run's -f/-s inputs actually were, so a later mismatch
    # between this replay file and the input files on disk is detectable.
    for dest, label in (("trajectory", "Trajectory"), ("structure", "Structure")):
        input_path = getattr(ns, dest, None)
        if input_path and Path(input_path).is_file():
            out.append(f"# {label} file: {input_path}")
            out.append(f"# {label} sha256: {_sha256_of_file(input_path)}")

    out.append("")

    # Separate optionals and positionals to preserve typical CLI ordering
    optionals: list[argparse.Action] = []
    positionals: list[argparse.Action] = []

    for action in parser._actions:
        # SUPPRESS-defaulted actions (-h/--help, -v/--version, --man, ...) are
        # fire-and-exit: argparse never sets a namespace attribute for them
        # unless invoked, so getattr(ns, action.dest) below would raise.
        # --replay/--out-replay are excluded for a different reason: they're
        # about the replay mechanism itself, not part of the run's effective
        # configuration.
        if action.default is argparse.SUPPRESS or action.dest in ("replay", "out_replay"):
            continue
        if action.option_strings:
            optionals.append(action)
        else:
            # positional arguments
            if action.dest != argparse.SUPPRESS:
                positionals.append(action)

    # ----- Write optionals -----
    for action in optionals:
        dest = action.dest
        cur = getattr(ns, dest)

        # Prefer a long option if present
        opt = next((s for s in action.option_strings if s.startswith("--")), action.option_strings[-1])

        # BooleanOptionalAction (best: explicit True/False)
        if isinstance(action, argparse.BooleanOptionalAction):
            if cur is True:
                out.append(shlex.quote(opt))
            else:
                # argparse creates the negated option strings; pick the one starting with --no-
                neg = next((s for s in action.option_strings if s.startswith("--no-")), None)
                if neg:
                    out.append(shlex.quote(neg))
                else:
                    out.append(f"# {opt} set to False (no explicit --no- form found)")
            continue

        # store_true / store_false
        if isinstance(action, argparse._StoreTrueAction):
            if cur:
                out.append(shlex.quote(opt))
            else:
                # Can't encode False without an explicit negation flag
                out.append(f"# {opt} is False (cannot be expressed without a --no-* option)")
            continue

        if isinstance(action, argparse._StoreFalseAction):
            if cur is False:
                out.append(shlex.quote(opt))
            else:
                out.append(f"# {opt} is True (cannot be expressed without a --no-* option)")
            continue

        # nargs='?' with const=True: bare flag => True, given a value => that value
        if action.nargs == "?" and action.const is True:
            if cur is False:
                out.append(f"# {opt} is False (bare flag omitted from replay)")
            elif cur is True:
                out.append(shlex.quote(opt))
            else:
                out.append(" ".join(shlex.quote(p) for p in (opt, str(cur))))
            continue

        # Multi-value options
        if action.nargs in ("+", "*") or isinstance(cur, (list, tuple)):
            if cur is None:
                out.append(
                    f"# {opt} is None (unset) - omitted, an empty '{opt}' would not replay (nargs requires a value)"
                )
                continue
            parts = [opt] + [str(x) for x in cur]
            out.append(" ".join(shlex.quote(p) for p in parts))
            continue

        # Single value options
        if cur is None:
            out.append(f"# {opt} is None (unset) - omitted so replay doesn't pass the literal string 'None'")
            continue
        out.append(" ".join(shlex.quote(p) for p in (opt, str(cur))))

    # ----- Write positionals (in order) -----
    if positionals:
        out.append("")
        out.append("# Positional arguments")
        for action in positionals:
            cur = getattr(ns, action.dest, None)
            if cur is None:
                continue
            if isinstance(cur, (list, tuple)):
                for x in cur:
                    out.append(shlex.quote(str(x)))
            else:
                out.append(shlex.quote(str(cur)))

    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def add_build_arguments(
    parser: argparse.ArgumentParser, require_inputs: bool = True,
    include_rotation: bool = True, include_center: bool = True,
    required_group: "argparse._ArgumentGroup | None" = None, optional_group: "argparse._ArgumentGroup | None" = None,
) -> tuple["argparse._ArgumentGroup", "argparse._ArgumentGroup"]:
    """Add the CLI arguments shared by 'CALM analyze sft', 'CALM analyze full',
    'CALM analyze lipids', and 'CALM analyze diffusion' for building the
    per-frame Fourier coefficient stack (SFT) from a trajectory. Returns
    (required_group, optional_group).

    `require_inputs` marks --trajectory/--structure as argparse-required -
    true for 'sft' and 'lipids', which always need them. 'full' passes
    False: they're individually optional there (only argparse-enforced as
    a whole "give --sft, or all three" requirement, via full.py's own
    check and its required_group's description), since that condition
    depends on an argument add_build_arguments doesn't add. Either way
    they are listed under "Required arguments" - the caller's group
    title/description says which flavor of "required" applies.

    -n/--index and --index-file are never argparse-required directly
    (regardless of `require_inputs`), since exactly one of them - not
    always the same one - is what's actually needed: a caller validates
    that either/or requirement itself via `validate_index_arguments`
    (`required=True` for 'sft'/'lipids'/'diffusion', which always need one
    of them; `required=False` for 'full', which folds the same check into
    its own "--sft, or all three" validation instead).

    `include_rotation` adds --rotate/--rotation-direction; `include_center`
    adds -C/--center. 'CALM analyze diffusion' omits both.

    `required_group`/`optional_group` let a caller pass in groups it
    already created (and already added its own arguments to, e.g.
    'CALM analyze lipids' putting --lipids first in "Required arguments",
    or 'CALM analyze full' giving its group a description explaining its
    "--sft, or -f/-s/-n" either/or relationship) instead of always
    creating fresh ones.
    """
    required = required_group if required_group is not None else parser.add_argument_group("Required arguments")
    optional = optional_group if optional_group is not None else parser.add_argument_group("Optional arguments")

    required.add_argument(
        '-f', '--trajectory', type=str, default=None, required=require_inputs, help="trajectory file (.xtc)"
    )
    required.add_argument(
        '-s', '--structure', type=str, default=None, required=require_inputs, help="structure file (.tpr)"
    )
    required.add_argument(
        '-n', '--index', type=str, default=None,
        help="MDAnalysis dynamic selection string for per-frame leaflet detection, e.g. 'name PO4' "
             "(ignored, with a warning, if --index-file is also given)",
    )
    required.add_argument(
        '--index-file', type=str, default=None,
        help="GROMACS-style index (.ndx) file with Upper/Lower groups (e.g. as written by "
             "'CALM link write_ndx'), for static leaflet membership instead of per-frame detection. "
             "Takes precedence over -n/--index if both are given. One of -n/--index-file is required.",
    )
    required.add_argument('-o', '--out', type=str, required=True, help="output directory")

    optional.add_argument('-F', '--From', default=0, type=int, help="first frame, inclusive (default: 0)")
    optional.add_argument('-U', '--Until', default=None, type=none_or_int, help="last frame, exclusive (default: end)")
    optional.add_argument('-S', '--Step', default=1, type=int, help="frame stride (default: 1)")
    optional.add_argument('--lambda_x', type=float, default=None, help="Fourier wavelength scale in x (nm)")
    optional.add_argument('--lambda_y', type=float, default=None, help="Fourier wavelength scale in y (nm)")
    optional.add_argument(
        '--gridsize', default=None, type=int,
        help="grid points per side (default: 100, raised automatically if needed to resolve "
             "lambda_x/lambda_y's own finest mode without aliasing - see --man)",
    )
    if include_center:
        optional.add_argument(
            '-C', '--center', default=None, type=str, help="MDAnalysis selection to center each frame on"
        )
    if include_rotation:
        optional.add_argument(
            '--rotate', default=False, action="store_true",
            help="rotation alignment per frame; requires --center",
        )
        optional.add_argument(
            '--rotation-direction', default=None, type=str,
            help="MDAnalysis selection defining the rotation reference direction; requires --rotate",
        )
    optional.add_argument(
        '--Remove-TMD', dest='remove_tmd', nargs='?', const=True, default=False, metavar='SELECTION',
        help="flag unsupported grid points as holes. With no value, protein "
             "atoms for hole detection come from --center's selection, which "
             "is then required; given a value (e.g. 'name BB SC1'), that "
             "selection is used instead and --center is not required (see --man)",
    )
    optional.add_argument(
        '--remove-solvent', dest='remove_solvent', default=None, metavar='SELECTION',
        help="MDAnalysis selection of atoms left out of every step: all other selections, centering, "
             "wrapping and unwrapping (e.g. 'name W NA CL', see --man)",
    )
    optional.add_argument(
        '--tmd-proximity-multiple', dest='tmd_proximity_multiple', default=2.0, type=float,
        help="how far (as a multiple of the lipid-packing threshold) an unsupported grid point can "
             "sit from a --Remove-TMD atom and still count as caused by it (default: 2.0, see --man)",
    )
    optional.add_argument(
        '--regularization', dest='regularize', default=False, action="store_true",
        help="enable Tikhonov regularization of the fit (see --man)",
    )
    optional.add_argument(
        '--min-balance', dest='min_balance', default=0.6, type=float,
        help="leaflet-split balance threshold for dynamic -n (default: 0.6, see --man)",
    )
    optional.add_argument(
        '--margin', dest='margin', default=2.0, type=float,
        help="leaflet margin-filter ratio for dynamic -n (default: 2.0, see --man)",
    )
    optional.add_argument("--replay", help="load arguments from a replay file")
    optional.add_argument("--out-replay", default=None, help="path to write this run's replay file")
    optional.add_argument('-W', '--Workers', default=1, type=int, help="parallel workers (default: 1)")
    optional.add_argument(
        '-c', '--clear', default=False, action=argparse.BooleanOptionalAction,
        help="remove existing .npy files in --out before running",
    )
    optional.add_argument(
        '--loud', default=False, action="store_true",
        help="also print info-level log messages to the console (default: only warnings/errors "
             "print; info-level messages still go to the replay log)",
    )

    return required, optional


def validate_index_arguments(parser: argparse.ArgumentParser, ns: argparse.Namespace, required: bool) -> None:
    """-n/--index and --index-file consistency check, shared by every subcommand `add_build_arguments` serves.

    `required=True` errors out if neither was given at all - 'sft',
    'lipids', and 'diffusion' always need one of them. 'full' passes
    `required=False` since it folds the same requirement into its own
    "--sft, or all three of -f/-s/-n" check instead, but still gets the
    "both given" warning below unconditionally.

    If both are given, --index-file takes precedence (a static ndx file is
    unambiguous; treating -n as dynamic-selection on top of it would be
    meaningless) - -n is not cleared here, just ignored downstream by
    `resolve_index_source`, and a warning names which one won.
    """
    if required and ns.index is None and ns.index_file is None:
        parser.error("One of -n/--index or --index-file is required.")
    if ns.index is not None and ns.index_file is not None:
        logger.warning(
            f"both -n/--index ({ns.index!r}) and --index-file ({ns.index_file!r}) were given - "
            "using --index-file; -n/--index is ignored."
        )


def resolve_index_source(ns: argparse.Namespace) -> tuple[dict[str, list[int]] | None, str | None]:
    """(ndx_groups, dynamic_selection): exactly one is not None, from --index-file/-n's own precedence.

    Replaces the old `try: _read_ndx(ndx) except FileNotFoundError:`
    sniffing (ambiguous - a typo'd --index-file path and a genuine dynamic
    selection string were indistinguishable by that alone) with an
    explicit, unambiguous choice: --index-file, when given, is always
    read as an ndx file - a missing/unreadable file is a real error, not
    a silent fallback to treating it as a selection string instead.
    """
    if ns.index_file is not None:
        return _read_ndx(ns.index_file), None
    return None, ns.index


def validate_remove_tmd_requires_center(parser: argparse.ArgumentParser, ns: argparse.Namespace) -> None:
    """--Remove-TMD given bare (no selection) needs --center to identify protein atoms for hole detection.

    Called internally by `validate_rotation_args`, which every subcommand
    that offers --Remove-TMD ('sft'/'full'/'lipids') calls directly.
    """
    if ns.center is None and ns.remove_tmd is True:
        parser.error(
            "--Remove-TMD with no selection requires --center: --center's "
            "selection identifies which atoms are protein for hole "
            "detection. Give --Remove-TMD its own selection instead "
            "(e.g. --Remove-TMD 'name BB SC1') to run it without --center."
        )


def validate_rotation_args(parser: argparse.ArgumentParser, ns: argparse.Namespace) -> None:
    """Shared --center/--rotate/--rotation-direction/--Remove-TMD
    consistency checks for 'CALM analyze sft', 'CALM analyze full', and
    'CALM analyze lipids'."""
    if ns.center is None:
        if ns.rotate:
            parser.error("--rotate requires --center")
        if ns.rotation_direction is not None:
            parser.error("--rotation-direction requires --center")
    validate_remove_tmd_requires_center(parser, ns)
    if ns.rotation_direction is not None and not ns.rotate:
        parser.error("--rotation-direction requires --rotate")


def _read_recorded_checksums(path: str) -> dict[str, str]:
    """Sha256 checksums recorded in a replay file's header (see `write_replay_file`),
    keyed by 'trajectory'/'structure'."""
    recorded: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        for label, dest in (("Trajectory", "trajectory"), ("Structure", "structure")):
            prefix = f"# {label} sha256: "
            if line.startswith(prefix):
                recorded[dest] = line[len(prefix):].strip()
    return recorded


def _verify_replay_checksums(replay_path: str, ns: argparse.Namespace) -> None:
    """Interactively confirm before continuing if a replayed run's -f/-s files
    no longer match the checksums recorded in `replay_path`.

    Requires a 'y'/'yes' answer on stdin to proceed; anything else
    (including no stdin to read, e.g. a non-interactive batch job) aborts
    the run, so a silently changed input file can't produce a result that
    looks like a faithful replay but isn't.
    """
    recorded = _read_recorded_checksums(replay_path)
    if not recorded:
        return

    mismatched = []
    for dest, label in (("trajectory", "Trajectory"), ("structure", "Structure")):
        recorded_hash = recorded.get(dest)
        current_path = getattr(ns, dest, None)
        if recorded_hash is None or not current_path or not Path(current_path).is_file():
            continue
        if _sha256_of_file(current_path) != recorded_hash:
            mismatched.append((label, current_path))

    if not mismatched:
        return

    print(f"WARNING: replaying {replay_path}, but the following input file(s) no longer match its recorded checksum:")
    for label, path in mismatched:
        print(f"  {label}: {path}")

    try:
        answer = input("Continue with these changed input files anyway? [y/N]: ").strip().lower()
    except EOFError:
        answer = ""

    if answer not in ("y", "yes"):
        raise SystemExit("Aborted: replayed input file(s) changed since the replay file was recorded.")


def apply_replay(
    parser: argparse.ArgumentParser, pre_ns: argparse.Namespace, remaining: list[str]
) -> argparse.Namespace:
    """Re-parse args with any --replay file's tokens prepended (so
    user-supplied CLI args on top of a replay still take priority)."""
    replayed: list[str] = []
    if pre_ns.replay:
        replayed = load_replay_args(pre_ns.replay)

    combined_argv = replayed + remaining
    ns = parser.parse_args(combined_argv)

    if pre_ns.replay:
        _verify_replay_checksums(pre_ns.replay, ns)

    return ns


class _CommentedLogFormatter(logging.Formatter):
    """Formats log records as '#'-prefixed lines so they read as comments in
    a CALM replay file (non-comment lines are parsed as CLI tokens on
    replay) rather than being executed as arguments."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        return "\n".join(f"# {line}" for line in message.splitlines())


class _MinimumLevelFilter(logging.Filter):
    """Passes log records at `level` and above."""

    def __init__(self, level: int) -> None:
        super().__init__()
        self.level = level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.level


def attach_replay_log_handler(
    replay_path: str,
    logger_name: str = "MDAnalysis",
    level: int = logging.INFO,
    console_level: int | None = None,
) -> logging.Handler:
    """Append `logger_name`'s log records (default: MDAnalysis's own logging,
    at INFO and above) to the replay file as '#'-prefixed comment lines, so
    replaying the file later parses them as comments rather than CLI
    arguments. When `console_level` is given, records at that level and
    above are also printed to the console via a second handler; records
    below it are recorded in the replay file alone. Handles propagation to
    the root logger itself here rather than through any other configuration,
    so `logger_name`'s records are handled exactly once, by these handlers."""
    handler = logging.FileHandler(replay_path, mode="a", encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(_CommentedLogFormatter("%(asctime)s %(name)s %(levelname)s: %(message)s"))

    target_logger = logging.getLogger(logger_name)
    target_logger.addHandler(handler)

    if console_level is not None:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(console_level)
        # tqdm's logging_redirect_tqdm copies a console handler's filters, not
        # its level, onto the handler it prints through; this filter carries
        # console_level over to it.
        console_handler.addFilter(_MinimumLevelFilter(console_level))
        console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        target_logger.addHandler(console_handler)

    target_logger.propagate = False
    effective_level = min(level, console_level) if console_level is not None else level
    if target_logger.level == logging.NOTSET or target_logger.level > effective_level:
        target_logger.setLevel(effective_level)

    return handler


if __name__ == "__main__":
    pass
