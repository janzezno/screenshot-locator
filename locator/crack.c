// Finds the 48-bit structure seeds that put structures in the given chunks.
//
// usage: crack PART PARTS (ADD RANGE X Z)...
//   PART   which share of the work to do, 0 to PARTS - 1; seed.py starts one process for each
//   ADD    region hash plus salt, modulo 2^48
//   RANGE  spacing - separation
//   X Z    chunk offset within the region, each 0 to RANGE - 1
// At least two. The first is the pivot: the one the search steps through. Its RANGE must not
// be a power of two.
// Writes each seed as 8 bytes in native order to stdout, and the finished percentage
// of this share to stderr, one number per line.
//
// java.util.Random keeps 48 bits of state, and nextInt(RANGE) is the top 31 bits
// modulo RANGE. (The rare retry inside nextInt, about 1 in 10^8, is ignored.) If RANGE is
// a power of two, it is the highest bits instead, and the low bits say nothing.
// - Low bits: if RANGE is even and not a power of two, the lowest bits of the result depend only on the low
//   20 bits of the seed. That removes most low parts before the upper 28 bits matter.
// - Pivot: the search runs over the state after its first step, where X fixes the
//   upper bits modulo the odd part of RANGE, so only every 25th, 13th... is visited.
// - Inner loop: the low 20 bits are fixed there, so 32-bit numbers can hold the rest.
//   It tests the pivot's Z and the second structure's X; few seeds pass both.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#define MASK ((1ULL << 48) - 1)
#define A 0x5DEECE66DULL
#define A_INVERSE 0xDFE05BCB1365ULL
#define MAX_STRUCTURES 64
#define BLOCK 1024

typedef struct { uint64_t add; uint32_t range, x, z, low; } Structure;

static Structure list[MAX_STRUCTURES];
static int count;

static uint64_t next(uint64_t s) { return (s * A + 11) & MASK; }

static uint64_t seed_of(uint64_t state) {
    return ((((state - 11) * A_INVERSE) ^ A) - list[0].add) & MASK;
}

static int is_power(uint32_t n) { return !(n & (n - 1)); }

// nextInt(range) from the 31 bits that the generator gives it.
static uint32_t draw(uint32_t range, uint32_t bits) {
    return is_power(range) ? (uint32_t)(((uint64_t)range * bits) >> 31) : bits % range;
}

// Only the bits below 20 of `seed` have to be right.
static int low_bits_fit(uint64_t seed) {
    for (int i = 0; i < count; i++) {
        const Structure *s = &list[i];
        uint64_t r = next((seed + s->add) ^ A);
        if (((r >> 17) ^ s->x) & s->low) return 0;
        r = next(r);
        if (((r >> 17) ^ s->z) & s->low) return 0;
    }
    return 1;
}

static int fits(uint64_t seed) {
    for (int i = 1; i < count; i++) {
        const Structure *s = &list[i];
        uint64_t r = next(((seed + s->add) ^ A) & MASK);
        if (draw(s->range, (uint32_t)(r >> 17)) != s->x) return 0;
        r = next(r);
        if (draw(s->range, (uint32_t)(r >> 17)) != s->z) return 0;
    }
    return 1;
}

static uint32_t odd_part(uint32_t n) { return n / (n & -n); }

// Inverse of an odd number modulo 2^32. Each round doubles the correct bits.
static uint32_t inverse_of(uint32_t n) {
    uint32_t inverse = n;
    for (int i = 0; i < 4; i++) inverse *= 2 - n * inverse;
    return inverse;
}

// Finds the numbers that equal WANT modulo ODD, without a division: the difference is a
// multiple of ODD when its product with INVERSE is at most LIMIT.
// For a power of two, the same formula checks that the number is in the right part of 2^31.
typedef struct { uint32_t odd, want, inverse, limit; } Test;

static Test test_for(uint32_t range, uint32_t wanted) {
    const uint32_t odd = odd_part(range), part = (1u << 31) / range;
    if (is_power(range)) return (Test){1, 1 + wanted * part, 1, part - 1};
    return (Test){odd, wanted % odd, inverse_of(odd), UINT32_MAX / odd};
}

static inline uint32_t passes(Test t, uint32_t number) {
    return (number + t.odd - t.want) * t.inverse <= t.limit;
}

// The inner loop: marks which of `size` states pass both tests, and returns whether any did.
// `add` is what the second structure adds to the pivot's seed.
// Not inlined, because gcc doesn't vectorize the loop inside main(), which is 5 times slower.
__attribute__((noinline))
static uint32_t test_block(uint8_t *hit, uint32_t size, uint64_t state, uint64_t add, Test z, Test x2) {
    // How much bits 17 and up of the next state, and bits 20 and up of the previous
    // state, change with each step. The step is a multiple of 2^20.
    const uint32_t jump = (uint32_t)((z.odd * A) << 3), jump_back = (uint32_t)(z.odd * A_INVERSE);
    const uint32_t a_high = (uint32_t)(A >> 20), a_shifted = (uint32_t)(A << 3);
    const uint64_t low20 = (1 << 20) - 1, back = (state - 11) * A_INVERSE;
    const uint32_t start = (uint32_t)((state * A + 11) >> 17), start_back = (uint32_t)(back >> 20);
    // Second structure: seed + ADD, as an upper part and fixed low bits.
    const uint64_t sum = ((back ^ A) & low20) + add;
    const uint32_t add_high = (uint32_t)(sum >> 20);
    const uint32_t fixed = (uint32_t)((((sum ^ A) & low20) * A + 11) >> 17);
    uint32_t any = 0;
    for (uint32_t k = 0; k < size; k++) {
        uint32_t number = (start + k * jump) & 0x7FFFFFFF;
        uint32_t high = (((start_back + k * jump_back) ^ a_high) + add_high) ^ a_high;
        uint32_t second = (high * a_shifted + fixed) & 0x7FFFFFFF;
        uint32_t good = passes(z, number) & passes(x2, second);
        hit[k] = good;
        any |= good;
    }
    return any;
}

int main(int argc, char **argv) {
    count = (argc - 3) / 4;
    if (argc < 11 || (argc - 3) % 4 || count > MAX_STRUCTURES) return 2;
    const int part = atoi(argv[1]), parts = atoi(argv[2]);
    if (part < 0 || part >= parts) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY); // or each byte 10 would become 13 and 10
#endif
    for (int i = 0; i < count; i++) {
        char **a = argv + 3 + 4 * i;
        Structure *s = &list[i];
        s->add = strtoull(a[0], NULL, 10);
        s->range = strtoul(a[1], NULL, 10);
        s->x = strtoul(a[2], NULL, 10);
        s->z = strtoul(a[3], NULL, 10);
        if (!s->range || s->x >= s->range || s->z >= s->range) return 2;
        s->low = is_power(s->range) ? 0 : (s->range & -s->range) - 1;
        if (s->low > 7) s->low = 7; // only bits 17 to 19 are in the low part
    }
    if (is_power(list[0].range)) return 2;
    const uint32_t range = list[0].range, odd = odd_part(range);
    const Test z = test_for(range, list[0].z), x2 = test_for(list[1].range, list[1].x);
    const uint64_t add = (list[1].add - list[0].add) & MASK;

    uint32_t *lows = malloc(sizeof(uint32_t) << 20);
    if (!lows) return 1;
    int n = 0;
    for (uint32_t low = 0; low < 1u << 20; low++)
        if (low_bits_fit(seed_of(low))) lows[n++] = low;

    int percent = 0;
    for (int i = part; i < n; i += parts) {
        const uint64_t low = lows[i];
        uint32_t first = 0; // lowest upper part that gives the pivot's X
        while (first < odd && (first * 8 + (uint32_t)(low >> 17)) % range != list[0].x) first++;
        const uint32_t steps = first == odd ? 0 : ((1u << 28) - first + odd - 1) / odd;
        const uint64_t base = ((uint64_t)first << 20) | low, step = (uint64_t)odd << 20;
        for (uint32_t from = 0; from < steps; from += BLOCK) {
            const uint32_t size = steps - from < BLOCK ? steps - from : BLOCK;
            uint8_t hit[BLOCK];
            if (!test_block(hit, size, base + from * step, add, z, x2)) continue;
            for (uint32_t k = 0; k < size; k++) {
                if (!hit[k]) continue;
                uint64_t seed = seed_of(base + (from + (uint64_t)k) * step);
                if (!fits(seed)) continue;
                fwrite(&seed, sizeof seed, 1, stdout);
            }
        }
        const int now = (int)(100LL * (i + 1) / n);
        if (now != percent) fprintf(stderr, "%d\n", percent = now);
    }
    free(lows);
    return fflush(stdout) ? 1 : 0;
}
