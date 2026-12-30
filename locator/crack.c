// Finds the 48-bit structure seeds that put structures in the given chunks.
//
// usage: crack THREADS (ADD RANGE X Z)...
//   ADD    region hash plus salt, modulo 2^48
//   RANGE  spacing - separation
//   X Z    chunk offset within the region, each 0 to RANGE - 1
// At least two. The first is the pivot: the one the search steps through.
// Writes each seed as 8 bytes in native order to stdout, and the finished percentage
// to stderr, one number per line.
//
// java.util.Random keeps 48 bits of state, and nextInt(RANGE) is the top 31 bits
// modulo RANGE. (The rare retry inside nextInt, about 1 in 10^8, is ignored.)
// - Low bits: if RANGE is even, the lowest bits of the result depend only on the low
//   20 bits of the seed. That removes most low parts before the upper 28 bits matter.
// - Pivot: the search runs over the state after its first step, where X fixes the
//   upper bits modulo the odd part of RANGE, so only every 25th, 13th... is visited.
// - Inner loop: the low 20 bits are fixed there, so 32-bit numbers can hold the rest.
//   It tests the pivot's Z and the second structure's X; few seeds pass both.
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
        if ((uint32_t)(r >> 17) % s->range != s->x) return 0;
        r = next(r);
        if ((uint32_t)(r >> 17) % s->range != s->z) return 0;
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

int main(int argc, char **argv) {
    count = (argc - 2) / 4;
    if (argc < 10 || (argc - 2) % 4 || count > MAX_STRUCTURES) return 2;
    for (int i = 0; i < count; i++) {
        char **a = argv + 2 + 4 * i;
        Structure *s = &list[i];
        s->add = strtoull(a[0], NULL, 10);
        s->range = strtoul(a[1], NULL, 10);
        s->x = strtoul(a[2], NULL, 10);
        s->z = strtoul(a[3], NULL, 10);
        if (!s->range || s->x >= s->range || s->z >= s->range) return 2;
        s->low = (s->range & -s->range) - 1;
        if (s->low > 7) s->low = 7; // only bits 17 to 19 are in the low part
    }
    const uint32_t range = list[0].range;
    const uint32_t odd = odd_part(range), want_z = list[0].z % odd;
    const uint32_t inverse = inverse_of(odd), limit = UINT32_MAX / odd;
    const uint32_t odd2 = odd_part(list[1].range), want_x2 = list[1].x % odd2;
    const uint32_t inverse2 = inverse_of(odd2), limit2 = UINT32_MAX / odd2;
    // How much bits 17 and up of the next state, and bits 20 and up of the previous
    // state, change with each step. The step is a multiple of 2^20.
    const uint32_t jump = (uint32_t)(((uint64_t)odd * A) << 3);
    const uint32_t jump_back = (uint32_t)(odd * A_INVERSE);
    const uint32_t a_high = (uint32_t)(A >> 20), a_shifted = (uint32_t)(A << 3);
    const uint64_t low20 = (1 << 20) - 1;

    uint32_t *lows = malloc(sizeof(uint32_t) << 20);
    if (!lows) return 1;
    int n = 0;
    for (uint32_t low = 0; low < 1u << 20; low++)
        if (low_bits_fit(seed_of(low))) lows[n++] = low;

    int done = 0;
    omp_set_num_threads(atoi(argv[1]));
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; i++) {
        const uint64_t low = lows[i];
        uint32_t first = 0; // lowest upper part that gives the pivot's X
        while (first < odd && (first * 8 + (uint32_t)(low >> 17)) % range != list[0].x) first++;
        const uint32_t steps = first == odd ? 0 : ((1u << 28) - first + odd - 1) / odd;
        const uint64_t base = ((uint64_t)first << 20) | low, step = (uint64_t)odd << 20;
        for (uint32_t from = 0; from < steps; from += BLOCK) {
            const uint32_t size = steps - from < BLOCK ? steps - from : BLOCK;
            const uint64_t state = base + from * step, back = (state - 11) * A_INVERSE;
            const uint32_t start = (uint32_t)((state * A + 11) >> 17);
            const uint32_t start_back = (uint32_t)(back >> 20);
            // Second structure: seed + ADD, as an upper part and fixed low bits.
            const uint64_t sum = ((back ^ A) & low20) + ((list[1].add - list[0].add) & MASK);
            const uint32_t add_high = (uint32_t)(sum >> 20);
            const uint32_t fixed = (uint32_t)((((sum ^ A) & low20) * A + 11) >> 17);
            uint8_t hit[BLOCK];
            uint32_t any = 0;
#pragma omp simd reduction(| : any)
            for (uint32_t k = 0; k < size; k++) {
                uint32_t z = (start + k * jump) & 0x7FFFFFFF;
                uint32_t high = (((start_back + k * jump_back) ^ a_high) + add_high) ^ a_high;
                uint32_t x2 = (high * a_shifted + fixed) & 0x7FFFFFFF;
                // True when the number minus the wanted one is a multiple of the odd part.
                uint32_t good = ((z + odd - want_z) * inverse <= limit)
                              & ((x2 + odd2 - want_x2) * inverse2 <= limit2);
                hit[k] = good;
                any |= good;
            }
            if (!any) continue;
            for (uint32_t k = 0; k < size; k++) {
                if (!hit[k]) continue;
                uint64_t seed = seed_of(base + (from + (uint64_t)k) * step);
                if (!fits(seed)) continue;
#pragma omp critical
                fwrite(&seed, sizeof seed, 1, stdout);
            }
        }
        int now;
#pragma omp atomic capture
        now = ++done;
        int percent = (int)(100LL * now / n);
        if (percent != (int)(100LL * (now - 1) / n)) fprintf(stderr, "%d\n", percent);
    }
    free(lows);
    return fflush(stdout) ? 1 : 0;
}
