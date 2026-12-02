/*******************************************************************************
**
** Title: ptv
**
** Author: Heinrich Stueer
**
** Description: Main modul of track.
** Dies ist eine abgespeckte Version vom Malik und Papantoniou (allerdings mit
** ein paar Anderungen)
** Created: 12.02.1998
** Changes:
**
*******************************************************************************/
/*
Copyright (c) 1990-2011 ETH Zurich

See the file license.txt for copying permission.
*/

/* ----- recent changes -------------------------------------------------------
  ad holten, 12-2012
  replaced:
        if		(filenumber < 10)	sprintf (filein,
"res/rt_is.%1d", filenumber); else if (filenumber < 100)	sprintf (filein,
"res/rt_is.%2d",  filenumber);
        else						sprintf (filein,
"res/rt_is.%3d", filenumber); by sprintf (filein, "res/rt_is.%d", filenumber);

  replaced:
        fp = fopen (filein, "r");
        if (! fp) printf("Can't open ascii file: %s\n", filein);
  by
        fp = fopen_rp (filein);		(fopen_rp prints an error message on
failure) if (!fp) return;
------------------------------------------------------------------------------*/

#include "tracking_run.h"
#include "track3d.h"
#include "track.h"
#include "optv_mem.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>


/* Returns 1 on success, 0 if the next frame did not fit in memory. */
int track3d_loop(tracking_run *run_info, int step) {
    framebuf_base *fb = run_info->fb;
    int count1 = track3d_link_frames(fb->buf[0], fb->buf[1], fb->buf[2], 
        run_info->tpar);
    
    if (count1 < 0) return 0;
    /* end of creation of links with decision check */

    printf("track3d step: %d, curr: %d, next: %d, links: %d\n",
            step, fb->buf[1]->num_parts, fb->buf[2]->num_parts,
            count1);

    /* for the average of particles and links */      // NOLINT  // NOLINT
    run_info->npart = run_info->npart + fb->buf[1]->num_parts;
    run_info->nlinks = run_info->nlinks + count1;

    fb_next(fb);
    if (!fb_save_frame_from_start(fb, step)) return 0;
    if (step < run_info->seq_par->last - 2) {
        if (!fb_load_frame_at_end(fb, step + 3, 0)) return 0;
    }
    return 1;
}

static double dist_sq(const double *a, double x, double y, double z) {
    return (a[0]-x)*(a[0]-x) + (a[1]-y)*(a[1]-y) + (a[2]-z)*(a[2]-z);
}

/* Particles sorted into a grid of boxes, so that a search looks at the boxes 
   around a position and not at all particles. A box is at least as large as the
   search box in each direction. The particles of a box are kept in the order of
   their numbers, and what a search finds is put in that order, so that results
   are the same as those of looking at all particles in turn. */
typedef struct {
    int nx, ny, nz;
    double x0, y0, z0, cx, cy, cz;
    int *start;  /* first entry of each box in idx, and one past the last */
    int *idx;    /* particle numbers */
    int all;     /* look at all particles instead: no grid could be made */
} grid3d;

static int cell_of(double v, double v0, double c, int n) {
    double k = floor((v - v0) / c);
    if (!(k > 0)) return 0;          /* also NaN */
    if (k > n - 1) return n - 1;
    return (int) k;
}

/* Returns 0 if memory ran out (optv_last_error() says so), else 1. */
static int grid_build(grid3d *g, const P *parts, int num, double dx, double dy, 
    double dz, size_t *held)
{
    int i, k, cell, any = 0;
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0}, ext, d[3], n[3], cells;
    size_t bytes;
    
    memset(g, 0, sizeof(grid3d));
    if (num < 0) num = 0;
    d[0] = dx; d[1] = dy; d[2] = dz;
    for (i = 0; i < 3; i++) 
        if (!(d[i] > 0) || !isfinite(d[i])) { g->all = 1; return 1; }
    
    for (i = 0; i < num; i++) {
        const double *x = parts[i].x;
        if (!isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2])) continue;
        if (!any) {
            lo[0] = hi[0] = x[0]; lo[1] = hi[1] = x[1]; lo[2] = hi[2] = x[2];
            any = 1;
        }
        if (x[0] < lo[0]) lo[0] = x[0];  if (x[0] > hi[0]) hi[0] = x[0];
        if (x[1] < lo[1]) lo[1] = x[1];  if (x[1] > hi[1]) hi[1] = x[1];
        if (x[2] < lo[2]) lo[2] = x[2];  if (x[2] > hi[2]) hi[2] = x[2];
    }
    
    /* Boxes of the size of the search box, but no more than about 4 for each 
       particle. */
    for (i = 0; i < 3; i++)
        if (!isfinite(hi[i] - lo[i])) { g->all = 1; return 1; }
    for (k = 0; ; k++) {
        if (k > 2100) { g->all = 1; return 1; }  /* d grew without end */
        for (i = 0, cells = 1; i < 3; i++) {
            ext = hi[i] - lo[i];
            n[i] = floor(ext / d[i]) + 1;
            if (n[i] > 1048576) {
                /* Wider boxes, not the rest of the axis in the last one */
                d[i] = ext / 1048575.0;
                n[i] = floor(ext / d[i]) + 1;
            }
            if (!(n[i] >= 1)) n[i] = 1;
            if (n[i] > 1048576) n[i] = 1048576;
            cells *= n[i];
        }
        if (cells <= 4.0 * num + 64) break;
        for (i = 0; i < 3; i++) d[i] *= 2;
    }
    g->nx = (int) n[0]; g->ny = (int) n[1]; g->nz = (int) n[2];
    g->x0 = lo[0]; g->y0 = lo[1]; g->z0 = lo[2];
    g->cx = d[0]; g->cy = d[1]; g->cz = d[2];
    
    bytes = ((size_t) cells + 1 + num) * sizeof(int);
    if (!optv_mem_reserve(bytes, "the search grid of 3D tracking", 
            "Reduce the number of particles.")) return 0;
    *held += bytes;
    g->start = (int *) calloc((size_t) cells + 1, sizeof(int));
    g->idx = (int *) malloc((num > 0 ? num : 1) * sizeof(int));
    if (g->start == NULL || g->idx == NULL) {
        optv_set_memory_error("Out of memory allocating the search grid of 3D "
            "tracking for %d particles.", num);
        return 0;
    }
    
    /* Count, then place, in the order of particle numbers. */
    for (i = 0; i < num; i++) {
        const double *x = parts[i].x;
        if (!isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2])) continue;
        cell = (cell_of(x[2], g->z0, g->cz, g->nz) * g->ny + 
            cell_of(x[1], g->y0, g->cy, g->ny)) * g->nx + 
            cell_of(x[0], g->x0, g->cx, g->nx);
        g->start[cell + 1]++;
    }
    for (cell = 0; cell < (int) cells; cell++) g->start[cell + 1] += g->start[cell];
    for (i = 0; i < num; i++) {
        const double *x = parts[i].x;
        if (!isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2])) continue;
        cell = (cell_of(x[2], g->z0, g->cz, g->nz) * g->ny + 
            cell_of(x[1], g->y0, g->cy, g->ny)) * g->nx + 
            cell_of(x[0], g->x0, g->cx, g->nx);
        /* start[cell] serves as the next free place, and is restored below */
        g->idx[g->start[cell]++] = i;
    }
    for (cell = (int) cells; cell > 0; cell--) g->start[cell] = g->start[cell - 1];
    g->start[0] = 0;
    return 1;
}

static void grid_free(grid3d *g) {
    free(g->start);
    free(g->idx);
    g->start = g->idx = NULL;
}

static int compare_ints(const void *a, const void *b) {
    int x = *(const int *) a, y = *(const int *) b;
    return (x > y) - (x < y);
}

/* The numbers of the particles in the search box around pos, in increasing 
   order, as looking at all of them in turn would find them. found[] has room for
   all particles. */
static int grid_search(const grid3d *g, const P *parts, int num, const double *pos,
    double dx, double dy, double dz, int *found)
{
    int i, j, a, b, xa, xb, ya, yb, za, zb, count = 0;
    
    if (g->all) {
        for (i = 0; i < num; i++)
            if (fabs(parts[i].x[0] - pos[0]) < dx && 
                fabs(parts[i].x[1] - pos[1]) < dy &&
                fabs(parts[i].x[2] - pos[2]) < dz) found[count++] = i;
        return count;
    }
    if (g->start == NULL || num <= 0) return 0;
    if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(pos[2])) return 0;
    
    xa = cell_of(pos[0] - dx, g->x0, g->cx, g->nx); 
    xb = cell_of(pos[0] + dx, g->x0, g->cx, g->nx);
    ya = cell_of(pos[1] - dy, g->y0, g->cy, g->ny);
    yb = cell_of(pos[1] + dy, g->y0, g->cy, g->ny);
    za = cell_of(pos[2] - dz, g->z0, g->cz, g->nz);
    zb = cell_of(pos[2] + dz, g->z0, g->cz, g->nz);
    
    for (a = za; a <= zb; a++) for (b = ya; b <= yb; b++) {
        int row = (a * g->ny + b) * g->nx;
        for (j = g->start[row + xa]; j < g->start[row + xb + 1]; j++) {
            i = g->idx[j];
            if (fabs(parts[i].x[0] - pos[0]) < dx && 
                fabs(parts[i].x[1] - pos[1]) < dy &&
                fabs(parts[i].x[2] - pos[2]) < dz) found[count++] = i;
        }
    }
    if (count > 1) qsort(found, count, sizeof(int), compare_ints);
    return count;
}

/* find_candidates_in_3d() of the particles in found[], which are in the order of
   their numbers. */
static int choose_candidates(const P *parts, const int *found, int num_found,
    const double *pos, int *indices, int max_cands)
{
    int f, i, k, far, count = 0;
    const double x = pos[0], y = pos[1], z = pos[2];
    double d;
    
    for (f = 0; f < num_found; f++) {
        i = found[f];
        if (count < max_cands) {
            indices[count++] = i;
            continue;
        }
        if (count == 0) continue;
        for (k = 1, far = 0; k < count; k++)
            if (dist_sq(parts[indices[k]].x, x, y, z) >
                dist_sq(parts[indices[far]].x, x, y, z)) far = k;
        d = dist_sq(parts[i].x, x, y, z);
        if (d < dist_sq(parts[indices[far]].x, x, y, z)) indices[far] = i;
    }
    return count;
}

/* track3d_link_frames() links the particles of curr to those of next, in three
   levels: with a previous link, with neighbours that have one, and the rest. 
   
   Returns: the number of links, or -1 if memory ran out (see optv_last_error()).
*/
int track3d_link_frames(frame *prev, frame *curr, frame *next, track_par *tpar) {
    int i, d, k, j, f;
    int orig_parts = curr->num_parts, next_parts = next->num_parts;
    int cand_indices[TRACK_CANDS_MAX];
    float decis[TRACK_CANDS_MAX];
    int linkdecis[TRACK_CANDS_MAX];
    vec3d predicted, vel;
    int nvel, num_found, num_cands, level;
    int count1 = 0;
    int max_cands = get_track_candidates();
    double dx = tpar->dvxmax, dy = tpar->dvymax, dz = tpar->dvzmax;
    grid3d next_grid, curr_grid;
    int *found = NULL;
    size_t held = 0, bytes;
    
    if (orig_parts < 0) orig_parts = 0;
    if (next_parts < 0) next_parts = 0;
    memset(&next_grid, 0, sizeof(next_grid));
    memset(&curr_grid, 0, sizeof(curr_grid));
    
    bytes = (size_t) (next_parts > orig_parts ? next_parts : orig_parts) * sizeof(int) 
        + sizeof(int);
    if (!optv_mem_reserve(bytes, "the search of 3D tracking", 
            "Reduce the number of particles.")) return -1;
    held += bytes;
    found = (int *) malloc(bytes);
    if (found == NULL) {
        optv_set_memory_error("Out of memory in the search of 3D tracking.");
        count1 = -1;
        goto finish;
    }
    if (!grid_build(&next_grid, next->path_info, next_parts, dx, dy, dz, &held) ||
        !grid_build(&curr_grid, curr->path_info, orig_parts, dx, dy, dz, &held)) 
    {
        count1 = -1;
        goto finish;
    }
    
    for (level = 1; level <= 3; level++) {
        for (i = 0; i < orig_parts; i++) {
            P *curr_path_inf = &curr->path_info[i];
            const double *base;   /* the position the acceleration is taken to */
            
            if (level == 1) {
                /* Particles with previous links */
                P *prev_path_inf;
                if (curr_path_inf->prev < 0) continue;
                if (curr_path_inf->prev >= prev->num_parts) continue;
                prev_path_inf = &prev->path_info[curr_path_inf->prev];
                for (d = 0; d < 3; d++)
                    predicted[d] = 2 * curr_path_inf->x[d] - prev_path_inf->x[d];
                base = prev_path_inf->x;
            } else {
                if (curr_path_inf->prev >= 0 || curr_path_inf->next >= 0) continue;
                if (level == 2) {
                    /* No previous link, but neighbours have one */
                    nvel = 0;
                    for (d = 0; d < 3; d++) vel[d] = 0.0;
                    num_found = grid_search(&curr_grid, curr->path_info, 
                        orig_parts, curr_path_inf->x, dx, dy, dz, found);
                    for (f = 0; f < num_found; f++) {
                        P *nbr;
                        j = found[f];
                        if (j == i) continue;
                        nbr = &curr->path_info[j];
                        if (nbr->prev < 0 || nbr->prev >= prev->num_parts) continue;
                        for (d = 0; d < 3; d++)
                            vel[d] += nbr->x[d] - prev->path_info[nbr->prev].x[d];
                        nvel++;
                    }
                    if (nvel == 0) continue;
                    for (d = 0; d < 3; d++) vel[d] /= nvel;
                    for (d = 0; d < 3; d++)
                        predicted[d] = curr_path_inf->x[d] + vel[d];
                } else {
                    /* The rest */
                    for (d = 0; d < 3; d++)
                        predicted[d] = curr_path_inf->x[d];
                }
                base = predicted;
            }
            
            num_found = grid_search(&next_grid, next->path_info, next_parts, 
                predicted, dx, dy, dz, found);
            num_cands = choose_candidates(next->path_info, found, num_found,
                predicted, cand_indices, max_cands);
            for (k = 0; k < num_cands; k++) {
                float acc = 0.0;
                for (d = 0; d < 3; d++) {
                    float diff = curr_path_inf->x[d] 
                        - 2 * next->path_info[cand_indices[k]].x[d] + base[d];
                    acc += diff * diff;
                }
                decis[k] = sqrtf(acc);
                linkdecis[k] = cand_indices[k];
            }
            if (num_cands > 1) {
                sort(num_cands, decis, linkdecis);
            }
            if (num_cands > 0 && next->path_info[linkdecis[0]].prev < 0) {
                curr_path_inf->next = linkdecis[0];
                next->path_info[linkdecis[0]].prev = i;
                count1++;
            } else {
                curr_path_inf->next = -1;
            }
        }
    }
    
finish:
    grid_free(&next_grid);
    grid_free(&curr_grid);
    free(found);
    optv_mem_release(held);
    return count1;
}

// Returns the number of candidates found within a 3D box centered at pos. If
// there are more than max_cands, those nearest to pos are taken.
int find_candidates_in_3d(frame *frm, vec3d pos, double dx, double dy, double dz, int *indices, int max_cands) {
    int i, k, far, count = 0, num_parts = frm->num_parts;
    const P *parts = frm->path_info;
    const double x = pos[0], y = pos[1], z = pos[2];
    double d;
    
    for (i = 0; i < num_parts; i++) {
        if (!(fabs(parts[i].x[0] - x) < dx)) continue;
        if (!(fabs(parts[i].x[1] - y) < dy)) continue;
        if (!(fabs(parts[i].x[2] - z) < dz)) continue;
        
        if (count < max_cands) {
            indices[count++] = i;
            continue;
        }
        
        /* No more room: keep the nearest. */
        if (count == 0) continue;
        for (k = 1, far = 0; k < count; k++)
            if (dist_sq(parts[indices[k]].x, x, y, z) >
                dist_sq(parts[indices[far]].x, x, y, z)) far = k;
        d = dist_sq(parts[i].x, x, y, z);
        if (d < dist_sq(parts[indices[far]].x, x, y, z)) indices[far] = i;
    }
    return count;
}
