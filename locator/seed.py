"""Find the world seed from structures whose start chunks are known.

Structure positions depend on the low 48 bits of the seed. `crack.c` lists every
48-bit seed that gives the right chunks. The template, rotation and mirroring then
pick among them: the seed decides those too.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from .placement import BUILT_IN_CODE, FACINGS

SOURCE = Path(__file__).with_name("crack.c")
BUILD = SOURCE.parent.parent / "build"

MASK = (1 << 48) - 1
MULTIPLIER = 0x5DEECE66D
INVERSE = 0xDFE05BCB1365
REGION_X, REGION_Z = 341873128712, 132897987541

MIN_STRUCTURES = 3
MAX_STRUCTURES = 40
MAX_CHANCE_SEEDS = 3e6  # memory; three portals, villages or camps stay below this
MAX_STEPS = 5e12  # about 5 minutes on 10 threads
MIN_PROBABILITY = 0.99
MIN_SUSPICION = 0.9  # lower, because it only names a structure to check
PARTS_PER_PROCESS = 4  # so that a slow core leaves its work to the others
# Guesses, on the careful side: how often all chunks are right, and how often the
# template and rotation read from a screenshot are right.
CHUNKS_RIGHT = 0.95
VARIANT_RIGHT = 0.9
SAMPLES = 1 << 16

# Structures whose first piece is drawn from a template pool.
STARTS_FROM_POOL = ("village", "abandoned_camp", "ancient_city", "bastion")
# Fortresses share the grid of bastions: of five draws, the first two give a fortress.
FORTRESS_DRAWS, NETHER_DRAWS = 2, 5
PORTALS = [f"portal_{i}" for i in range(1, 11)]
GIANT_PORTALS = [f"giant_portal_{i}" for i in range(1, 4)]
_SHIPS = [f"{side}_{part}" for side in ("sideways", "rightsideup") for part in ("full", "fronthalf", "backhalf")]
_UPSIDE_DOWN = [f"upsidedown_{part}" for part in ("full", "fronthalf", "backhalf")]
# In the game's order. "_degraded" is left out because it is easy to misjudge, and
# each list simply has every name twice.
OCEAN_SHIPS = ["with_mast", *_UPSIDE_DOWN, *_SHIPS] * 2
BEACHED_SHIPS = ["with_mast", *_SHIPS, "with_mast", *_SHIPS[3:]]


@dataclass(frozen=True)
class Grid:
    """Placement grid of a structure set, with what the seed adds to it."""

    spacing: int
    range: int  # spacing - separation
    salt: int
    one_in: int = 1  # only this fraction of the valid chunks gets the structure


def load_grid(path):
    placement = json.loads(Path(path).read_text())["placement"]
    if placement["type"] != "minecraft:random_spread" or "spread_type" in placement:
        raise ValueError(f"{path} does not use plain random_spread placement")
    one_in = 1
    if "frequency" in placement:
        if placement["frequency_reduction_method"] != "legacy_type_1":
            raise ValueError(f"{path} uses an unknown frequency rule")
        one_in = round(1 / placement["frequency"])
    spacing = placement["spacing"]
    return Grid(spacing, spacing - placement["separation"], placement["salt"], one_in)


def load_bastion_kinds(path):
    """The kinds of bastion in the order of the pool, which has each kind once."""
    elements = json.loads(Path(path).read_text())["elements"]
    return [e["element"]["location"].split("/")[1] for e in elements for _ in range(e["weight"])]


def load_start_pool(path):
    """Names of the pieces a structure can start with, each as often as its weight."""
    elements = json.loads(Path(path).read_text())["elements"]
    return [
        e["element"]["location"].rsplit("/", 1)[-1] for e in elements for _ in range(e["weight"])
    ]


@dataclass(frozen=True)
class Sighting:
    """A structure found in a screenshot."""

    structure: str
    template: str  # file name without folders and suffix, or the kind of a bastion
    chunk: tuple[int, int]
    rotation: int  # clockwise quarter turns, of the first piece
    mirror: bool
    grid: Grid
    start_pool: tuple[str, ...] = ()  # only for STARTS_FROM_POOL


class Random:
    """java.util.Random for an array of seeds at once."""

    def __init__(self, seeds):
        self.state = (np.asarray(seeds, dtype=np.uint64) ^ np.uint64(MULTIPLIER)) & np.uint64(MASK)

    def bits(self, count):
        self.state = (self.state * np.uint64(MULTIPLIER) + np.uint64(11)) & np.uint64(MASK)
        return self.state >> np.uint64(48 - count)

    def int(self, bound):
        """nextInt(bound), without its retry, which happens about once in 10^7."""
        if bound & (bound - 1) == 0:
            return (self.bits(31) * np.uint64(bound)) >> np.uint64(31)
        return self.bits(31) % np.uint64(bound)

    def float(self):
        return self.bits(24) / 2**24

    def long(self):
        """nextLong() modulo 2^64."""
        high, low = self.bits(32), self.bits(32).astype(np.uint32).astype(np.int32)
        return (high << np.uint64(32)) + low.astype(np.int64).astype(np.uint64)


def _wrap(number):
    return np.uint64(number % (1 << 64))


def _structure_random(seeds, chunk):
    """The generator the game uses to build the structure in this chunk."""
    random = Random(seeds)
    a, b = random.long(), random.long()
    return Random((a * _wrap(chunk[0])) ^ (b * _wrap(chunk[1])) ^ seeds)


def _index_in(names, wanted):
    return np.array([name == wanted for name in names])


def variant_fits(sighting, seeds):
    """Whether each seed gives the sighting its template, rotation and mirroring."""
    seeds = np.asarray(seeds, dtype=np.uint64)
    template = sighting.template.removesuffix("_degraded")

    if sighting.structure == "ruined_portal":
        fits = np.zeros(len(seeds), dtype=bool)
        # How many numbers are drawn before the template depends on the biome.
        for skipped in range(3):
            random = _structure_random(seeds, sighting.chunk)
            # Two are drawn only by a portal on the surface.
            possible = random.float() >= 0.5 if skipped == 2 else True
            if skipped:
                random.float()
            giant = random.float() < 0.05
            state = random.state
            small_index = random.int(len(PORTALS))
            random.state = state
            giant_index = random.int(len(GIANT_PORTALS))
            named = np.where(
                giant,
                _index_in(GIANT_PORTALS, template)[giant_index],
                _index_in(PORTALS, template)[small_index],
            )
            turned = random.int(4) == sighting.rotation
            mirrored = (random.float() >= 0.5) == sighting.mirror
            fits |= possible & named & turned & mirrored
        return fits

    random = _structure_random(seeds, sighting.chunk)
    if sighting.structure in BUILT_IN_CODE:
        turn = (sighting.rotation, sighting.mirror)
        if turn not in FACINGS:
            return np.zeros(len(seeds), dtype=bool)
        return random.int(4) == FACINGS.index(turn)
    fits = random.int(4) == sighting.rotation
    if sighting.structure == "shipwreck":
        state = random.state
        ocean = _index_in(OCEAN_SHIPS, template)[random.int(len(OCEAN_SHIPS))]
        random.state = state
        beached = _index_in(BEACHED_SHIPS, template)[random.int(len(BEACHED_SHIPS))]
        return fits & (ocean | beached)
    if sighting.structure in STARTS_FROM_POOL:
        names = sighting.start_pool
        return fits & _index_in(names, template)[random.int(len(names))]
    return fits  # outposts and igloos have a single template


def chunk_fits(sighting, seeds):
    """Whether each seed puts the structure in its chunk."""
    seeds = np.asarray(seeds, dtype=np.uint64)
    grid, (x, z) = sighting.grid, sighting.chunk
    random = Random(seeds + np.uint64(_region_add(sighting)))
    fits = random.int(grid.range) == x % grid.spacing
    fits &= random.int(grid.range) == z % grid.spacing
    if grid.one_in > 1:
        random = Random(seeds ^ _wrap((x >> 4) ^ ((z >> 4) << 4)))
        random.bits(32)
        fits &= random.int(grid.one_in) == 0
    if sighting.structure == "bastion":
        fits &= _structure_random(seeds, sighting.chunk).int(NETHER_DRAWS) >= FORTRESS_DRAWS
    return fits


def _region_add(sighting):
    grid = sighting.grid
    region_x, region_z = (c // grid.spacing for c in sighting.chunk)
    return (region_x * REGION_X + region_z * REGION_Z + grid.salt) & MASK


def world_seeds(structure_seed):
    """Full seeds the game can pick at random that have these low 48 bits.

    The game draws a random seed with one nextLong(), which has only 48 bits of
    state, so usually one full seed is left and not 65,536.
    """
    low = np.uint64((structure_seed & 0xFFFFFFFF) << 16)
    second = low | np.arange(1 << 16, dtype=np.uint64)
    first = ((second - np.uint64(11)) * np.uint64(INVERSE)) & np.uint64(MASK)
    signed_low = (second >> np.uint64(16)).astype(np.uint32).astype(np.int32)
    full = ((first >> np.uint64(16)) << np.uint64(32)) + signed_low.astype(np.int64).astype(np.uint64)
    return full[full & np.uint64(MASK) == structure_seed].astype(np.int64).tolist()


def typed_seed(structure_seed):
    """The seed if it was typed as text or a small number, else None.

    Text becomes a 32-bit number, so all higher bits repeat its sign.
    """
    signed = structure_seed - (1 << 48) if structure_seed >> 47 else structure_seed
    return signed if -(1 << 31) <= signed < 1 << 31 else None


@dataclass(frozen=True)
class SeedCandidate:
    structure_seed: int
    probability: float
    variants: tuple[bool, ...]  # for each sighting, whether template and turn agree


@dataclass(frozen=True)
class SeedSearch:
    candidates: list[SeedCandidate]  # likeliest first
    total: int  # how many seeds give the right chunks
    doubts: list[str]


class Cancelled(Exception):
    """The search was stopped before it finished."""


class Job:
    """Lets another thread watch and stop a running search."""

    def __init__(self):
        self.percent = 0  # never goes down
        self.cancelled = False
        self._stage = (0, 1)  # where the running search starts in the work, and its share
        self._parts = []  # percentage of each part of the running search
        self._runs = []
        self._lock = Lock()  # so that a cancel can't slip in while a process starts

    def stage(self, start, share):
        """For work of several searches: which fraction of it the next one is."""
        self._stage = (start, share)

    def split(self, parts):
        self._parts = [0] * parts

    def report(self, part, percent):
        with self._lock:
            self._parts[part] = percent
            start, share = self._stage
            done = 100 * start + share * sum(self._parts) / len(self._parts)
            self.percent = max(self.percent, int(done + 1e-6))

    def start(self, command, output):
        with self._lock:
            if self.cancelled:
                raise Cancelled
            run = subprocess.Popen(command, stdout=output, stderr=subprocess.PIPE, text=True)
            self._runs.append(run)
            return run

    def cancel(self):
        with self._lock:
            self.cancelled = True
            for run in self._runs:
                run.kill()  # does nothing if it has already ended


def _odd_part(number):
    return number // (number & -number)


def _is_power_of_two(number):
    return _odd_part(number) == 1


def _low_bits(sighting):
    """How many bits of X and Z the low part of the seed decides."""
    if _is_power_of_two(sighting.grid.range):
        return 0  # the game takes the highest bits then
    even = sighting.grid.range // _odd_part(sighting.grid.range)
    return 2 * min(3, even.bit_length() - 1)


def search_steps(sightings):
    """Roughly how many seeds the search visits."""
    low = max(1, 2**20 / 2 ** sum(map(_low_bits, sightings)))
    return low * 2**28 / max(_odd_part(s.grid.range) for s in sightings)


def _check(sightings):
    if not MIN_STRUCTURES <= len(sightings) <= MAX_STRUCTURES:
        raise ValueError(f"need {MIN_STRUCTURES} to {MAX_STRUCTURES} structures")
    regions = Counter()
    for s in sightings:
        name = f"{s.structure.replace('_', ' ')} at chunk {s.chunk[0]}, {s.chunk[1]}"
        if any(c % s.grid.spacing >= s.grid.range for c in s.chunk):
            raise ValueError(f"no seed can put a {name}")
        region = (s.structure, *(c // s.grid.spacing for c in s.chunk))
        regions[region] += 1
        if regions[region] > 1:
            raise ValueError(f"the {name} is too close to another one in the list; remove one")


def _chance_seeds(sightings):
    """How many wrong seeds would give all chunks if the chunks were independent.

    Those with the same grid range are not: once one fits, the others often do too, so
    there can be far more.
    """
    return 2**48 / math.prod(s.grid.range**2 * s.grid.one_in for s in sightings)


def _program():
    """Path of the compiled search, built when the source is newer."""
    program = BUILD / ("crack.exe" if sys.platform == "win32" else "crack")
    if program.exists() and program.stat().st_mtime >= SOURCE.stat().st_mtime:
        return program
    BUILD.mkdir(exist_ok=True)
    problem = "the seed search needs a C compiler: gcc or clang"
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        built = Path(folder) / program.name
        for compiler in ("gcc", "clang", "cc"):
            # Not every compiler knows "native", and it only makes the search faster.
            for options in (["-O3", "-march=native"], ["-O3"]):
                command = [compiler, *options, str(SOURCE), "-o", str(built)]
                try:
                    subprocess.run(command, check=True, capture_output=True, text=True, errors="replace")
                except FileNotFoundError:
                    break
                except subprocess.CalledProcessError as error:
                    problem = f"{compiler} could not build the seed search: {error.stderr.strip()}"
                else:
                    built.replace(program)
                    return program
    raise ValueError(problem)


def structure_seeds(sightings, job=None):
    """Every 48-bit seed that puts all sightings in their chunks."""
    job = job or Job()
    # The first two are tested in the fast loop, so they should rule out the most. The search
    # can't step through a range that is a power of two, so the first is never one.
    def strength(sighting):
        size = sighting.grid.range
        return size if _is_power_of_two(size) else _odd_part(size)

    first = max(sightings, key=lambda s: _odd_part(s.grid.range))
    rest = [s for s in sightings if s is not first]
    ordered = [first, *sorted(rest, key=strength, reverse=True)]
    arguments = []
    for s in ordered:
        offset = (c % s.grid.spacing for c in s.chunk)
        arguments += map(str, (_region_add(s), s.grid.range, *offset))
    program = _program()
    processes = max(1, (os.cpu_count() or 1) - 2)  # leaves the computer usable
    parts = processes * PARTS_PER_PROCESS
    job.split(parts)

    def search(part):
        # The seeds go to a file, so that a full pipe can't block the search while only
        # the progress is being read.
        with tempfile.TemporaryFile() as found:
            command = [program, str(part), str(parts), *arguments]
            with job.start(command, found) as run:
                for line in run.stderr:
                    if line.strip().isdigit():
                        job.report(part, int(line))
            if job.cancelled:
                raise Cancelled
            if run.returncode:
                raise subprocess.CalledProcessError(run.returncode, command)
            job.report(part, 100)
            found.seek(0)
            return found.read()

    with ThreadPoolExecutor(processes) as pool:
        output = b"".join(pool.map(search, range(parts)))
    seeds = np.sort(np.frombuffer(output, dtype=np.uint64))
    for s in sightings:
        seeds = seeds[chunk_fits(s, seeds)]  # also applies the outpost's 1 in 5 rule
    return seeds


def _luck(sightings):
    """How often a wrong seed agrees with each template and rotation.

    Measured on seeds that have nothing to do with them.
    """
    others = np.random.default_rng(0).integers(0, 1 << 48, SAMPLES, dtype=np.uint64)
    return np.array([max(1, variant_fits(s, others).sum()) / SAMPLES for s in sightings])


def _evidence(fits, luck):
    """What the templates and rotations say for each seed, as a logarithm of odds."""
    return np.where(
        fits,
        np.log(VARIANT_RIGHT / luck)[:, None],
        np.log((1 - VARIANT_RIGHT) / (1 - luck))[:, None],
    ).sum(axis=0)


def find_seed(sightings, shown=5, job=None):
    _check(sightings)
    chance = _chance_seeds(sightings)
    if chance > MAX_CHANCE_SEEDS:
        raise ValueError("these structures allow too many seeds; add another one")
    if search_steps(sightings) > MAX_STEPS:
        raise ValueError("this search would take too long; add another structure, best a shipwreck")

    seeds = structure_seeds(sightings, job)
    if not len(seeds):
        doubt = "no seed gives all these chunks: one may be wrong or from another world"
        return SeedSearch([], 0, [doubt])

    fits = np.array([variant_fits(s, seeds) for s in sightings])
    evidence = _evidence(fits, _luck(sightings))
    # Bayes: each seed against "a chunk is wrong, so the true seed is not in the list".
    chance = max(chance, len(seeds))
    log_odds = evidence + math.log(CHUNKS_RIGHT / (1 - CHUNKS_RIGHT) / chance)
    scale = max(0.0, float(log_odds.max()))
    odds = np.exp(log_odds - scale)
    probability = odds / (odds.sum() + math.exp(-scale))

    best = np.argsort(-probability, kind="stable")[:shown]
    candidates = [
        SeedCandidate(int(seeds[i]), float(probability[i]), tuple(fits[:, i].tolist()))
        for i in best
    ]
    doubts = []
    if candidates[0].probability < MIN_PROBABILITY:
        doubts.append(
            "the structures don't single out one seed yet; add another one, "
            "best of a type that is not in the list"
        )
    return SeedSearch(candidates, len(seeds), doubts)


def suspect_structure(sightings, job=None):
    """Index of the structure that is probably wrong, for a list without a certain seed."""
    blame = blames(sightings, job)
    suspect = max(blame, key=blame.get, default=None)
    return suspect if suspect is not None and blame[suspect] >= MIN_SUSPICION else None


def blames(sightings, job=None):
    """How probable it is that only this one is wrong, for each structure worth a search.

    Leaves out each structure in turn. It is probably wrong if a seed then
    explains all the others, templates and rotations included.
    """
    _check(sightings)
    job = job or Job()
    luck = _luck(sightings)
    searches = []  # what is left out, the rest, and the odds of a seed before its evidence
    for i in range(len(sightings)):
        rest = sightings[:i] + sightings[i + 1 :]
        if len(rest) < MIN_STRUCTURES or _chance_seeds(rest) > MAX_CHANCE_SEEDS:
            continue
        # Before looking, "only this one is wrong" is one of many explanations.
        prior = -math.log(len(sightings) * max(1, _chance_seeds(rest)))
        best = prior + np.log(VARIANT_RIGHT / np.delete(luck, i)).sum()
        if best > math.log(MIN_SUSPICION / (1 - MIN_SUSPICION)):  # else never clear
            searches.append((i, rest, prior))
    steps = [search_steps(rest) for _, rest, _ in searches]
    if sum(steps) > MAX_STEPS:
        return {}

    blame = {}  # odds that only this one is wrong
    others = 1.0  # odds of everything else, against "more than one is wrong"
    for number, (i, rest, prior) in enumerate(searches):
        job.stage(sum(steps[:number]) / sum(steps), steps[number] / sum(steps))
        seeds = structure_seeds(rest, job)
        fits = np.array([variant_fits(s, seeds) for s in rest])
        prior = min(prior, -math.log(len(sightings) * max(1, len(seeds))))
        odds = np.exp(prior + _evidence(fits, np.delete(luck, i)))
        innocent = chunk_fits(sightings[i], seeds)  # these seeds explain the whole list
        others += odds[innocent].sum()
        blame[i] = odds[~innocent].sum()
    total = others + sum(blame.values())
    return {i: float(odds / total) for i, odds in blame.items()}
