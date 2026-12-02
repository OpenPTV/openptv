/****************************************************************************

Routine:	       	correspondences.c

Author/Copyright:      	Hans-Gerd Maas

Address:	      	Institute of correcteddesy and Photogrammetry
	      		ETH - Hoenggerberg
	      		CH - 8093 Zurich

Creation Date:	       	1988/89

Description:	       	establishment of correspondences for 2/3/4 cameras

****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "correspondences.h"
#include "optv_mem.h"

/* Bytes held per stored candidate: point number, correlation and distance. */
#define CAND_BYTES (sizeof(int) + 2*sizeof(double))


/* quicksort for list of correspondences in order of match quality */
/* 4 camera version */

/* quicksort_con is helper function to run the 
   qs_con() when the left = 0, right = num - 1
   Arguments:
   pointer to the n_tupel array of candidates for correspondence
    important to hold the .corr property that is sorted in this function
    uses quicksort algorithm https://en.wikipedia.org/wiki/Quicksort
   integer num length of the array
*/
void quicksort_con (n_tupel	*con, int num){
  if (num > 0) qs_con (con, 0, num-1);
}

void qs_con (n_tupel *con, int left, int right){
  register int	i, j;
  double       	xm;
  n_tupel      	temp;

  i = left;	j = right;	xm = con[(left+right)/2].corr;

  do
    {
      while (con[i].corr > xm  &&  i<right)	i++;
      while (xm > con[j].corr  &&  j>left)	j--;

      if (i <= j)
	{
	  temp = con[i];
	  con[i] = con[j];
	  con[j] = temp;
	  i++;	j--;
	}
    }
  while (i <= j);

  if (left < j)	 qs_con (con, left, j);
  if (i < right) qs_con (con, i, right);
}


/* quicksort_target_y() uses quicksort algorithm to 
   sort targets in y-order by calling the function
   qs_target_y(target *pix, 0, num-1); see below
   
   Arguments:
   pointer to an array of targets *pix
   integer num equal to the length of the array pix
*/

void quicksort_target_y (target *pix, int num) {
  if (num > 0) qs_target_y (pix, 0, num-1);
}

/* qs_target_y() uses quicksort algorithm to 
   sort targets in y-order.
   Arguments:
   pointer to an array of targets *pix
   left, right are integers positions in the
   array. To sort the complete array, use
   qs_target_y(target *pix, 0, len(pix)-1)
   according to https://en.wikipedia.org/wiki/Quicksort
   Note: 
   y in OpenPTV is the vertical direction, 
   x is from left to right and z towards the camera
*/
void qs_target_y (target *pix, int left, int right){
  register int	i, j;
  double ym;
  target temp;

  i = left;	j = right;	ym = pix[(left+right)/2].y;

  do {
      while (pix[i].y < ym  &&  i<right)	i++;
      while (ym < pix[j].y  &&  j>left)	j--;

      if (i <= j) {
        temp = pix[i];
        pix[i] = pix[j];
        pix[j] = temp;
        i++; j--;
      }
  } while (i <= j);

  if (left < j)	qs_target_y (pix, left, j);
  if (i < right) qs_target_y (pix, i, right);
}

/* quicksort_coord2d_x() uses quicksort algorithm to 
   sort coordinate array in x-order by calling the function
   qs_coord2d_x (crd, left, right) see below
   
   Arguments:
   pointer to an array of coordinates 
   integer num equal to the length of the array pix
*/
void quicksort_coord2d_x (coord_2d *crd, int num) {
	if (num > 0) qs_coord2d_x (crd, 0, num-1);
}

void qs_coord2d_x (coord_2d	*crd, int left, int right){
	register int	i, j;
	double			xm;
	coord_2d		temp;

	i = left;	j = right;	xm = crd[(left+right)/2].x;

	do
	{
		while (crd[i].x < xm  &&  i<right)	i++;
		while (xm < crd[j].x  &&  j>left)	j--;

		if (i <= j)
		{
			temp = crd[i];
			crd[i] = crd[j];
			crd[j] = temp;
			i++;	j--;
		}
	}
	while (i <= j);

	if (left < j)	qs_coord2d_x (crd, left, j);
	if (i < right)	qs_coord2d_x (crd, i, right);
}

/****************************************************
 *  Memory management                               *
 ****************************************************/

/*  deallocate_target_usage_marks() deallocates all subarrays and the top
    array of target usage marks. Assumes all unallocated subarrays are 
    pointing to NULL so deallocation is simple. This setting is handled by
    the allocation function.
    
    Arguments:
    int** tusage - the usage marks array of arrays.
    int num_cams - 
*/
void deallocate_target_usage_marks(int** tusage, int num_cams) {
    int cam;
    for (cam = 0; cam < num_cams; cam++) {
        free(tusage[cam]); 
    }
    free(tusage);
}

/*  allocate_target_usage_marks() allocates space for per-camera
    arrays marking whether a certain target was used . If some allocation
    failed, it cleans up memory and returns NULL. Allocated arrays are zeroed
    out initially by the C library.
    
    Arguments:
    int num_cams - number of cameras.
    int max_targets - length of each per-camera array; must be at least the
        largest number of targets seen in any camera.
*/
int** allocate_target_usage_marks(int num_cams, int max_targets) {
    int cam, error=0;
    int **tusage;
    
    tusage = (int**) malloc(num_cams * sizeof(int *));
    if (tusage == NULL) return NULL;
    
    for (cam = 0; cam < num_cams; cam++) {
        if (error == 0) {
            tusage[cam] = (int *) calloc(max_targets, sizeof(int));
            if (tusage[cam] == NULL) 
                error = 1;
        } else {
            tusage[cam] = NULL; /* So free() can be called without corruption */
        }
    }
    if (error == 0) 
        return tusage;
    
    deallocate_target_usage_marks(tusage, num_cams);
    return NULL;
}

/*  safely_allocate_target_usage_marks() is allocate_target_usage_marks() for at
    most MIN_SCRATCH_TARGETS targets in each camera. */
int** safely_allocate_target_usage_marks(int num_cams) {
    return allocate_target_usage_marks(num_cams, MIN_SCRATCH_TARGETS);
}

/* The number of targets is kept before each list, in a room that keeps the list
   aligned. */
#define LIST_ROOM 16
static int list_length(correspond *list) {
    return *(int *) ((char *) list - LIST_ROOM);
}

/*  deallocate_adjacency_lists() deallocates all pairwise arrays of posisible
    correspondence between targets, including the per-target candidate arrays,
    and gives their memory budget back. Assumes all unallocated subarrays are 
    pointing to NULL so deallocation is simple. This setting is handled by
    the allocation function. "Adjacency" denotes connection in the conceptual
    targets graph.
    
    Arguments:
    correspond* lists[4][4]  - the array of arrays to clear.
    int num_cams - number of cameras to handle (up to 4).
*/
void deallocate_adjacency_lists(correspond* lists[4][4], int num_cams) {
    int c1, c2, i, num;
    size_t bytes;
    
    for (c1 = 0; c1 < num_cams - 1; c1++) {
        for (c2 = c1 + 1; c2 < num_cams; c2++) {
            if (lists[c1][c2] == NULL) continue;
            
            num = list_length(lists[c1][c2]);
            bytes = (size_t) num * sizeof(correspond);
            for (i = 0; i < num; i++) {
                if (lists[c1][c2][i].n > 0) 
                    bytes += (size_t) lists[c1][c2][i].n * CAND_BYTES;
                free(lists[c1][c2][i].corr); /* holds the others too */
            }
            optv_mem_release(bytes);
            free((char *) lists[c1][c2] - LIST_ROOM);
            lists[c1][c2] = NULL;
        }
    }
}

/*  safely_allocate_adjacency_lists() Allocates and initializes pairwise 
    adjacency lists. Candidate arrays are not allocated here: match_pairs()
    allocates for each target exactly as many candidates as it has. If an 
    error occurs, cleans up memory, sets the optv error message and returns 0, 
    otherwise returns 1.
    
    Arguments:
    correspond* lists[4][4] - an existing array of arrays of pointers,
        where allocations will be stored.
    int num_cams - number of cameras to handle (up to 4).
    int *target_counts - an array holding the number of targets in each camera.
*/
int safely_allocate_adjacency_lists(correspond* lists[4][4], int num_cams, 
    int *target_counts) 
{
    int c1, c2, error=0;
    char *block;

    for (c1 = 0; c1 < num_cams - 1; c1++) {
        for (c2 = c1 + 1; c2 < num_cams; c2++) {
            lists[c1][c2] = NULL;
        }
    }

    for (c1 = 0; c1 < num_cams - 1 && !error; c1++) {
        for (c2 = c1 + 1; c2 < num_cams; c2++) {
            if (!optv_mem_reserve(
                    (size_t) target_counts[c1] * sizeof(correspond),
                    "the target correspondence lists",
                    "Reduce the number of detected targets per image (e.g. "
                    "raise the grey value threshold or the minimal target "
                    "sum of grey values).")) 
            {
                error = 1;
                break;
            }
            
            /* calloc leaves n = 0 and all candidate pointers NULL. */
            block = (char *) calloc(1, LIST_ROOM + 
                (size_t) target_counts[c1] * sizeof(correspond));
            if (block != NULL) {
                *(int *) block = target_counts[c1];
                lists[c1][c2] = (correspond *) (block + LIST_ROOM);
            } else {
                optv_mem_release((size_t) target_counts[c1] * sizeof(correspond));
                optv_set_memory_error("Out of memory allocating the correspondence "
                    "lists for %d targets. Reduce the number of targets.",
                    target_counts[c1]);
                error = 1;
                break;
            }
        }
    }
    
    if (error == 0) return 1;
    
    deallocate_adjacency_lists(lists, num_cams);
    return 0;
}

/*  four_camera_matching() marks candidate cliques found from adjacency lists.
    
    Arguments:
    correspond *list[4][4] - the pairwise adjacency lists.
    int base_target_count - number of turgets in the base camera (first camera)
    double accept_corr - minimal correspondence grade for acceptance.
    n_tupel *scratch - scratch buffer to fill with candidate clique data.
    int scratch_size - size of the scratch space. Upon reaching it, the search
        is terminated and only the candidates found by then are returned. A
        return value equal to scratch_size therefore means "buffer full": 
        correspondences() then enlarges the buffer and searches again.
    
    Returns:
    int, the number of candidate cliques found.
*/
int four_camera_matching(correspond *list[4][4], int base_target_count, 
    double accept_corr, n_tupel *scratch, int scratch_size) 
{
    int i, j, k, l, m, n, o; /* Target counters */
    int p1, p2, p3, p4, p41, p42; /* target pointers */
    int matched = 0;
    double corr;
    
    for (i = 0; i < base_target_count; i++) {
      p1 = list[0][1][i].p1;
      for (j=0; j<list[0][1][i].n; j++) {
        p2 = list[0][1][i].p2[j];
        for (k=0; k<list[0][2][i].n; k++) {
          p3 = list[0][2][i].p2[k];
          
          /* Do cameras 2 and 3 agree? Asked before going over the candidates
             of camera 4, as the answer, usually no, doesn't depend on them. 
             A target appears in a candidates list once at most. */
          for (m = 0; m < list[1][2][p2].n; m++)
            if (list[1][2][p2].p2[m] == p3) break;
          if (m == list[1][2][p2].n) continue;
          
          for (l=0; l<list[0][3][i].n; l++) {
            p4 = list[0][3][i].p2[l];
            for (n = 0; n < list[1][3][p2].n; n++) {
              p41 = list[1][3][p2].p2[n];
              if (p4 != p41) continue;
              for (o = 0; o < list[2][3][p3].n; o++) {
                  p42 = list[2][3][p3].p2[o];
                  if (p4 != p42) continue;
                  
                  corr = (list[0][1][i].corr[j]
                    + list[0][2][i].corr[k]
                    + list[0][3][i].corr[l]
                    + list[1][2][p2].corr[m]
                    + list[1][3][p2].corr[n]
                    + list[2][3][p3].corr[o])
                    / (list[0][1][i].dist[j]
                    + list[0][2][i].dist[k]
                    + list[0][3][i].dist[l]
                    + list[1][2][p2].dist[m]
                    + list[1][3][p2].dist[n]
                    + list[2][3][p3].dist[o]);
                  
                  if (corr <= accept_corr)
                      continue;

                  /*accept as preliminary match */
                  scratch[matched].p[0] = p1;
                  scratch[matched].p[1] = p2;
                  scratch[matched].p[2] = p3;
                  scratch[matched].p[3] = p4;
                  scratch[matched].corr = corr;
                  
                  matched++;
                  if (matched == scratch_size) {
                      return matched;
                  }
              }
            }
          } /* 4th camera candidates */
        } /* 3rd camera candidates */
      } /* 2nd camera candidates */
    } /* 1st camera targets*/
    return matched;
}

/*  three_camera_matching() marks candidate 3-cliques found from adjacency 
    lists.
    
    Arguments:
    correspond *list[4][4] - the pairwise adjacency lists.
    int num_cams - the number of cameras in the scene.
    int *target_counts - number of turgets in each camera.
    double accept_corr - minimal correspondence grade for acceptance.
    n_tupel *scratch - scratch buffer to fill with candidate clique data.
    int scratch_size - size of the scratch space. Upon reaching it, the search
        is terminated and only the candidates found by then are returned. A
        return value equal to scratch_size therefore means "buffer full": 
        correspondences() then enlarges the buffer and searches again.
    int **tusage - record of currently used/unused targets in each camera.
        Targets that are already marked used (e.g. by quadruplets) will not be
        taken to build triplets.
    
    Returns:
    int, the number of candidate cliques found.
*/
int three_camera_matching(correspond *list[4][4], int num_cams, 
    int *target_counts, double accept_corr, n_tupel *scratch, int scratch_size,
    int** tusage)
{
    int matched = 0;
    int i1, i2, i3, n; /* camera indices */
    int i, j, k, m; /* corresp. target indices */
    int p1, p2, p3; /* pair indicators */
    double corr;
    
    for (i1 = 0; i1 < num_cams - 2; i1++) {
        for (i = 0; i < target_counts[i1]; i++) {
            for (i2 = i1 + 1; i2 < num_cams - 1; i2++) {
                p1 = list[i1][i2][i].p1;
                if (p1 < 0 || p1 >= target_counts[i1] || tusage[i1][p1] > 0) continue;
                
                for (j = 0; j < list[i1][i2][i].n; j++) {
                    p2 = list[i1][i2][i].p2[j];
                    if (p2 < 0 || p2 >= target_counts[i2] || tusage[i2][p2] > 0) continue;

                    for (i3 = i2 + 1; i3 < num_cams; i3++)
                        for (k = 0; k < list[i1][i3][i].n; k++) {
                            p3 = list[i1][i3][i].p2[k];
                            if (p3 < 0 || p3 >= target_counts[i3] || tusage[i3][p3] > 0) continue;
						  						  
                            for (m = 0; m < list[i2][i3][p2].n; m++) {
                                if (p3 != list[i2][i3][p2].p2[m]) continue;
                                
                                /* accept as preliminary match */
                                corr = (list[i1][i2][i].corr[j]
                                    + list[i1][i3][i].corr[k]
                                    + list[i2][i3][p2].corr[m])
                                    / (list[i1][i2][i].dist[j]
                                    + list[i1][i3][i].dist[k]
                                    + list[i2][i3][p2].dist[m]);
                                
                                if (corr <= accept_corr)
                                    continue;
                                
                                /* This to catch the 4th (excluded) camera */
                                for (n = 0; n < num_cams; n++) 
                                    scratch[matched].p[n] = -2;
                                
                                scratch[matched].p[i1] = p1;
                                scratch[matched].p[i2] = p2;
                                scratch[matched].p[i3] = p3;
                                scratch[matched].corr = corr;
                                
                                matched++;
                                if (matched == scratch_size) {
                                    return matched;
                                }
                            }
                    }
                }
            }
        }
    }
    return matched;
}

int consistent_pair_matching(correspond *list[4][4], int num_cams, 
    int *target_counts, double accept_corr, n_tupel *scratch, int scratch_size,
    int** tusage)
{
    int matched = 0;
    int i1, i2, n; /* camera indices */
    int i, p1, p2;
    double corr;
    
    for (i1 = 0; i1 < num_cams - 1; i1++) {
        for (i2 = i1 + 1; i2 < num_cams; i2++) {
            for (i=0; i < target_counts[i1]; i++) {
                p1 = list[i1][i2][i].p1;
                if (p1 < 0 || p1 >= target_counts[i1] || tusage[i1][p1] > 0) continue;

                /* if the candidate is the only one, there is no ambiguity. 
                   we only take unambiguous pairs.
                */
                if (list[i1][i2][i].n != 1) continue;

                p2 = list[i1][i2][i].p2[0];
                if (p2 < 0 || p2 >= target_counts[i2] || tusage[i2][p2] > 0) continue;

                corr = list[i1][i2][i].corr[0] / list[i1][i2][i].dist[0];
                if (corr <= accept_corr) continue;

                /* This to catch the excluded cameras */
                for (n = 0; n < num_cams; n++) 
                    scratch[matched].p[n] = -2;
                
                scratch[matched].p[i1] = p1;
                scratch[matched].p[i2] = p2;
                scratch[matched].corr = corr;
                
                matched++;
                if (matched == scratch_size) {
                    return matched;
                }
            }
        }
    }
    return matched;
}

/****************************************************************************/
/*         Other components of the correspondence process                   */
/****************************************************************************/

static int candidate_limit = 0;
static candidate_stats cand_stats = {0, 0, 0, 0, 0.0};

void set_candidate_limit(int limit) {
    candidate_limit = (limit <= 0) ? 0 : ((limit < 2) ? 2 : limit);
}
int get_candidate_limit(void) { return candidate_limit; }
const candidate_stats *get_candidate_stats(void) { return &cand_stats; }

/* Reserves memory for candidates. Asking for each target would be slow, so that
   more is reserved at once and kept in `room`. */
#define RESERVE_AHEAD ((size_t) 1024 * 1024)
static int reserve_candidates(size_t bytes, size_t *room) {
    const char *what = "the epipolar match candidates";
    const char *hint = "Dense images produce many candidates per target. "
        "Reduce the epipolar search zone (volume parameters "
        "eps0 / the observed volume size), tighten the "
        "candidate similarity limits (cn, cnx, cny, csumg), "
        "reduce the number of detected targets, or set a "
        "limit on candidates (set_candidate_limit).";
    
    if (bytes > *room && optv_mem_reserve(bytes + RESERVE_AHEAD, what, hint))
        *room += bytes + RESERVE_AHEAD;
    
    if (bytes > *room) {
        /* Near the limit only what is needed is asked for. */
        optv_clear_error();
        if (!optv_mem_reserve(bytes - *room, what, hint)) {
            optv_mem_release(*room);
            *room = 0;
            return 0;
        }
        *room = bytes;
    }
    *room -= bytes;
    return 1;
}

/* Best first. This is the grade corr/dist by which matches are accepted and
   ranked, written without division because dist may be 0. */
static int compare_grade(const void *a, const void *b) {
    const candidate *c1 = (const candidate *) a, *c2 = (const candidate *) b;
    double g1 = c1->corr * c2->tol, g2 = c2->corr * c1->tol;
    
    if (g1 != g2) return (g1 > g2) ? -1 : 1;
    return (c1->pnr > c2->pnr) - (c1->pnr < c2->pnr);
}

static void start_candidate_stats(void) {
    memset(&cand_stats, 0, sizeof(cand_stats));
    cand_stats.limit = candidate_limit;
    optv_clear_warning();
}

static int compare_pnr(const void *a, const void *b) {
    const candidate *c1 = (const candidate *) a, *c2 = (const candidate *) b;
    return (c1->pnr > c2->pnr) - (c1->pnr < c2->pnr);
}

/*  match_pairs() finds for each target in each source camera the candidate
    targets for correspondence on the other cameras by projecting epipolar 
    lines.
    
    Arguments:
    correspond *list[4][4] - pairwise adjacency lists to be filled with the
        results. Each is a buffer long enough to contain data for all targets
        in the source camera of the pair.
    coord_2d **corrected - the flat-image metric coordinates of targets, by
        camera, x-sorted. Epipolar lines are projected in flat coordinates.
    frame *frm - frame data and reference target properties (similarity of
        size and brightness are used to determine correlation score).
    volume_par *vpar, control_par *cpar, Calibration **calib - scene 
        parameters.
*/
int match_pairs(correspond *list[4][4], coord_2d **corrected, 
    frame *frm, volume_par *vpar, control_par *cpar, Calibration **calib) 
{
    size_t room = 0; /* reserved and not used yet */
    int i1, i2, i, j, pt1, count, max_targets = 0;
    double xa12, ya12, xb12, yb12; /* Epipolar line edges */
    candidate *cand;
    correspond *item;
    
    start_candidate_stats();
    
    /* A target cannot have more candidates than there are targets in the
       other image, so this scratch space can never overflow. */
    for (i = 0; i < cpar->num_cams; i++) {
        if (frm->num_targets[i] > max_targets) max_targets = frm->num_targets[i];
    }
    cand = (candidate *) malloc((max_targets > 0 ? max_targets : 1) 
        * sizeof(candidate));
    if (cand == NULL) {
        optv_set_memory_error("Out of memory allocating the candidate search "
            "buffer for %d targets. Reduce the number of targets.", 
            max_targets);
        return 0;
    }
    
    for (i1 = 0; i1 < cpar->num_cams - 1; i1++) {
        for (i2 = i1 + 1; i2 < cpar->num_cams; i2++) {
            for (i=0; i<frm->num_targets[i1]; i++) {
                if (corrected[i1][i].x == PT_UNUSED) continue;
                
                item = &(list[i1][i2][i]);
                
                epi_mm (corrected[i1][i].x, corrected[i1][i].y, 
                    calib[i1], calib[i2], cpar->mm, 
                    vpar, &xa12, &ya12, &xb12, &yb12);
                
                /* origin point in the list */
                item->p1 = i;
                pt1 = corrected[i1][i].pnr;

                /* search for a conjugate point in corrected[i2] */
                count = find_all_candidates(corrected[i2], frm->targets[i2],
                    frm->num_targets[i2], xa12, ya12, xb12, yb12, 
                    frm->targets[i1][pt1].n, frm->targets[i1][pt1].nx,
                    frm->targets[i1][pt1].ny, frm->targets[i1][pt1].sumg, cand, 
                    vpar, cpar, calib[i2]);
                
                cand_stats.searches++;
                if (count <= 0) {
                    item->n = 0;
                    continue;
                }
                cand_stats.total_found += count;
                if (count > cand_stats.max_found) cand_stats.max_found = count;
                
                /* Keep the best, in the order that they were found. */
                if (cand_stats.limit > 0 && count > cand_stats.limit) {
                    cand_stats.truncated++;
                    qsort(cand, count, sizeof(candidate), compare_grade);
                    count = cand_stats.limit;
                    qsort(cand, count, sizeof(candidate), compare_pnr);
                }
                
                /* Store exactly the candidates found. The budget check is
                   what stops very dense scenes from exhausting memory. */
                if (!reserve_candidates((size_t) count * CAND_BYTES, &room)) {
                    free(cand);
                    return 0;
                }
                
                /* One block, the doubles first for alignment. */
                item->corr = (double *) malloc((size_t) count * CAND_BYTES);
                if (item->corr == NULL) {
                    optv_mem_release((size_t) count * CAND_BYTES + room);
                    optv_set_memory_error("Out of memory storing %d match candidates "
                        "for one target. Reduce the epipolar search zone or "
                        "the number of targets.", count);
                    free(cand);
                    return 0;
                }
                
                item->dist = item->corr + count;
                item->p2 = (int *) (item->dist + count);
                
                for (j = 0; j < count; j++) {
                    item->p2[j] = cand[j].pnr;
                    item->corr[j] = cand[j].corr;
                    item->dist[j] = cand[j].tol;
                }
                item->n = count;
            }
        }
    }
    
    optv_mem_release(room);
    free(cand);
    
    if (cand_stats.truncated > 0) {
        optv_set_warning("The candidate limit of %d dropped match candidates "
            "in %d of %d searches (%.1f%%), so matches may be missing or "
            "different. Searches found up to %d candidates, %.1f on average. "
            "Raise the limit, or reduce the number of candidates: a smaller "
            "epipolar search zone (eps0, observed volume) or stricter "
            "similarity limits (cn, cnx, cny, csumg).", 
            cand_stats.limit, cand_stats.truncated, cand_stats.searches,
            100.0 * cand_stats.truncated / cand_stats.searches, 
            cand_stats.max_found, 
            cand_stats.total_found / cand_stats.searches);
    }
    return 1;
}

/*  take_best_candidates() takes candidates out of a candidate list by their
    correlation measure. A candidate is not taken if it has been marked used
    for a larger clique or for a same-size clique with a better correlation 
    score.
    
    Arguments:
    n_tupel *src - the array of candidates. sorted in place by correlation 
        score.
    n_tupel *dst - an array to receive the chosen cliques in order. Must have
        enough space allocated.
    int num_cams - the number of cameras in the scene, which defines the size
        of other parameters.
    int num_cands - number of elements in ``src``.
    int **tusage - record of currently used/unused targets in each camera.
        Targets that are already marked used (e.g. by quadruplets) will not be
        taken.
    
    Returns:
    the number of cliques taken from the candidate list.
*/
int take_best_candidates(n_tupel *src, n_tupel *dst, 
    int num_cams, int num_cands, int **tusage) 
{
    int cand, cam, tnum, has_used_target, taken = 0;
    
    /* sort candidates by match quality (.corr) */
    quicksort_con (src, num_cands);
    
    /*  take quadruplets from the top to the bottom of the sorted list
        only if none of the points has already been used */
    for (cand = 0; cand < num_cands; cand++) {
        has_used_target = 0;
        for (cam = 0; cam < num_cams; cam++) {
            tnum = src[cand].p[cam];
            
            /* if any correspondence in this camera, check that target is free */
            if ((tnum > -1) && (tusage[cam][tnum] > 0)) {
                has_used_target = 1;
                break;
            }
        }
        
        if (has_used_target == 1) continue;
        
        /* Only now can we commit to marking used targets. */
        for (cam = 0; cam < num_cams; cam++) {
            tnum = src[cand].p[cam];
            if (tnum > -1)
                tusage[cam][tnum]++;
        }
        dst[taken] = src[cand];
        for (cam = num_cams; cam < 4; cam++) dst[taken].p[cam] = -1;
        taken++;
    }
    return taken;
}

/****************************************************************************/
/*         Full correspondence process                                      */
/****************************************************************************/

/*  grow_scratch() doubles the buffer of candidate cliques when the matching
    routines filled it up (they stop at the buffer end, which would silently
    lose matches). The extra memory is checked against the budget and 
    reserved; the caller releases it with the other reservations.
    
    Arguments:
    n_tupel **scratch - the buffer, reallocated.
    int *scratch_size - its length in elements, updated.
    size_t *reserved - running total of reserved bytes, updated.
    
    Returns:
    1 on success, 0 if the budget or the memory ran out (error message set).
*/
static int grow_scratch(n_tupel **scratch, int *scratch_size, size_t *reserved)
{
    int i, new_size = *scratch_size * 2;
    size_t extra = (size_t) (new_size - *scratch_size) * sizeof(n_tupel);
    n_tupel *tmp;
    
    if (new_size < *scratch_size) {   /* int overflow */
        optv_set_error("Too many candidate matches. Reduce the epipolar "
            "search zone or the number of targets.");
        return 0;
    }
    if (!optv_mem_reserve(extra, "the candidate matches",
        "Dense images produce very many candidate matches. Reduce the "
        "epipolar search zone (volume parameters eps0 / the observed volume "
        "size), tighten the candidate similarity limits (cn, cnx, cny, "
        "csumg), raise the minimal correspondence grade (corrmin), reduce "
        "the number of detected targets, or set a limit on candidates "
        "(set_candidate_limit)."))
        return 0;
    
    tmp = (n_tupel *) realloc(*scratch, (size_t) new_size * sizeof(n_tupel));
    if (tmp == NULL) {
        optv_mem_release(extra);
        optv_set_memory_error("Out of memory storing %d candidate matches. Reduce "
            "the epipolar search zone or the number of targets.", new_size);
        return 0;
    }
    for (i = *scratch_size; i < new_size; i++) {
        tmp[i].p[0] = tmp[i].p[1] = tmp[i].p[2] = tmp[i].p[3] = -1;
        tmp[i].corr = 0.0;
    }
    *scratch = tmp;
    *scratch_size = new_size;
    *reserved += extra;
    return 1;
}

/*  correspondences() generates a list of tuple target numbers (one for each
    camera), denoting the set of targets all corresponding to one 3D position. 
    Candidates are preferred by the number of cameras invoilved (more is 
    better) and the correspondence score calculated using epipolar lines.
    
    Arguments:
    frame *frm - a frame struct holding the observed targets and their number
        for each camera.
    coord_2d **corrected - for each camera, an array of the flat-image 
        coordinates corresponding to the targets in frm (the .pnr property
        says which is which), sorted by the X coordinate. 
    volume_par *vpar - epipolar search zone and criteria for correspondence.
    control_par *cpar - general scene parameters s.a. image size.
    Calibration **calib - array of pointers to each camera's calibration 
        parameters.
    
    Output Arguments:
    int match_counts[] - output buffer of 4, for any number of cameras.
        stores the number of matches for each clique size, in descending
        clique size order. The last element stores the total.
    
    Returns:
    n_tupel con - the sorted list of correspondences in descending quality
        order. NULL if memory ran out or exceeded the budget (see
        optv_mem.h); optv_last_error() then says what to reduce. Also NULL if
        the number of cameras is not 1 to 4 or a pnr is out of range.
*/
n_tupel *correspondences (frame *frm, coord_2d **corrected, 
  volume_par *vpar, control_par *cpar, Calibration **calib, int match_counts[])
{
  int 	i, j, p1, match0;
  n_tupel *con0, *con;
  correspond *list[4][4];
  int **tim;
  int scratch_n, scratch_size, ok = 1;
  size_t fixed_bytes;
  int nmax = 0; /* largest number of targets in any camera */
  
  /* Now, so that those of the call before don't stay if this one fails early. */
  start_candidate_stats();
  
  if (cpar->num_cams < 1 || cpar->num_cams > 4) {
      optv_set_error("Correspondences can be found for 1 to 4 cameras and "
          "not %d.", cpar->num_cams);
      return NULL;
  }
  for (i = 0; i < cpar->num_cams; i++) {
      for (j = 0; j < frm->num_targets[i]; j++) {
          if (corrected[i][j].x == PT_UNUSED) continue;
          if (corrected[i][j].pnr < 0 || 
              corrected[i][j].pnr >= frm->num_targets[i]) 
          {
              optv_set_error("A flat coordinate of camera %d refers to target "
                  "%d of %d.", i + 1, corrected[i][j].pnr, frm->num_targets[i]);
              return NULL;
          }
      }
      if (frm->num_targets[i] > nmax) nmax = frm->num_targets[i];
  }
  if (nmax < 1) nmax = 1;
  
  /* Candidate cliques can outnumber targets (ambiguities), so the scratch
     space keeps the legacy minimum size and grows beyond it for big frames. */
  scratch_n = (nmax > MIN_SCRATCH_TARGETS) ? nmax : MIN_SCRATCH_TARGETS;
  scratch_size = 4*scratch_n;   /* con0 grows past it if it overflows */
  
  /* Allocation of scratch buffers for internal tasks and return-value 
     space. The matching routines are given a scratch size of 4*scratch_n, so
     allocate that much regardless of the number of cameras. The budget is
     checked first so a too large problem fails with advice, not by swapping.
  */
  fixed_bytes = 2 * (size_t) 4 * scratch_n * sizeof(n_tupel)
      + (size_t) cpar->num_cams * nmax * sizeof(int)
      + (size_t) nmax * sizeof(candidate);
  if (!optv_mem_reserve(fixed_bytes, "the correspondence search buffers",
      "Reduce the number of detected targets per image (e.g. raise the grey "
      "value threshold or the minimal target sum of grey values).")) 
  {
      return NULL;
  }
  
  con0 = (n_tupel *) malloc(4*scratch_n * sizeof(n_tupel));
  con = (n_tupel *) malloc(4*scratch_n * sizeof(n_tupel)); 
  if (con0 == NULL || con == NULL) {
      optv_set_memory_error("Out of memory allocating the correspondence search "
          "buffers for %d targets. Reduce the number of targets.", nmax);
      free(con0);
      free(con);
      optv_mem_release(fixed_bytes);
      return NULL;
  }
  
  tim = allocate_target_usage_marks(cpar->num_cams, nmax);
  if (tim == NULL) {
      optv_set_memory_error("Out of memory allocating the target usage marks for "
          "%d targets. Reduce the number of targets.", nmax);
      free(con0);
      free(con);
      optv_mem_release(fixed_bytes);
      return NULL;
  }
  
  /* allocate memory for lists of correspondences. On failure the function
     itself sets the error message. */
  if (safely_allocate_adjacency_lists(list, cpar->num_cams, frm->num_targets) == 0) {
      deallocate_target_usage_marks(tim, cpar->num_cams);
      free(con0);
      free(con);
      optv_mem_release(fixed_bytes);
      return NULL;
  }

/* if I understand correctly, the number of matches cannot be more than the number of
   targets (dots) in the first image. In the future we'll replace it by the maximum
   number of targets in any image (if we will implement the cyclic search) but for 
   a while we always start with the cam1
*/     	
  for (i=0; i<4; i++)  match_counts[i] = 0; 

  /* Generate adjacency lists: mark candidates for correspondence.
     matching  1 -> 2,3,4  +  2 -> 3,4  +  3 -> 4 */
  if (!match_pairs(list, corrected, frm, vpar, cpar, calib)) {
      deallocate_adjacency_lists(list, cpar->num_cams);
      deallocate_target_usage_marks(tim, cpar->num_cams);
      free(con0);
      free(con);
      optv_mem_release(fixed_bytes);
      return NULL;
  }

  /*   search consistent quadruplets in the list */
  if (cpar->num_cams == 4) {
    do {
        match0 = four_camera_matching(list, frm->num_targets[0], 
            vpar->corrmin, con0, scratch_size);
    } while (match0 >= scratch_size && 
        (ok = grow_scratch(&con0, &scratch_size, &fixed_bytes)));
    if (!ok) goto fail;
    
    match_counts[0] = take_best_candidates(con0, con, cpar->num_cams, match0, tim);
    match_counts[3] += match_counts[0];
  }

  /*   search consistent triplets :  123, 124, 134, 234 */
  if ((cpar->num_cams == 4 && cpar->allCam_flag == 0) || cpar->num_cams == 3) {
    do {
        match0 = three_camera_matching(list, cpar->num_cams, 
            frm->num_targets, vpar->corrmin, con0, scratch_size, tim);
    } while (match0 >= scratch_size && 
        (ok = grow_scratch(&con0, &scratch_size, &fixed_bytes)));
    if (!ok) goto fail;
    
    match_counts[1] = take_best_candidates(con0, &(con[match_counts[3]]), 
        cpar->num_cams, match0, tim);
    match_counts[3] += match_counts[1];
  }
  
  /*   search consistent pairs :  12, 13, 14, 23, 24, 34 */
  if(cpar->num_cams > 1 && cpar->allCam_flag == 0) {
      do {
          match0 = consistent_pair_matching(list, cpar->num_cams, 
              frm->num_targets, vpar->corrmin, con0, scratch_size, tim);
      } while (match0 >= scratch_size && 
          (ok = grow_scratch(&con0, &scratch_size, &fixed_bytes)));
      if (!ok) goto fail;
                
      match_counts[2] = take_best_candidates(con0, &(con[match_counts[3]]), 
          cpar->num_cams, match0, tim);
      match_counts[3] += match_counts[2];
  }
  
  /* give each used pix the correspondence number */
  for (i = 0; i < match_counts[3]; i++) {
      for (j = 0; j < cpar->num_cams; j++) {
          /* Skip cameras without a correspondence obviously. */
          if (con[i].p[j] < 0) continue;
          
          p1 = corrected[j][con[i].p[j]].pnr;
          if (p1 > -1 && p1 < 1202590843) {
                frm->targets[j][p1].tnr= i;
          }
	}
  }
  
  /* free all other allocations */
  deallocate_adjacency_lists(list, cpar->num_cams);
  deallocate_target_usage_marks(tim, cpar->num_cams);
  free (con0);
  optv_mem_release(fixed_bytes);

  return con;

fail:
  deallocate_adjacency_lists(list, cpar->num_cams);
  deallocate_target_usage_marks(tim, cpar->num_cams);
  free(con0);
  free(con);
  optv_mem_release(fixed_bytes);
  return NULL;
}

