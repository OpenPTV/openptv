/* Header for the old correspondences code. */

#ifndef CORRESPONDENCES_H
#define CORRESPONDENCES_H

#include "tracking_frame_buf.h"
#include "parameters.h"
#include "calibration.h"
#include "epi.h"
#include "optv_mem.h"

/* Minimal scratch size (in targets) for candidate matches. Larger frames get
   proportionally more. */
#define MIN_SCRATCH_TARGETS 20240

typedef struct
{
  int     p[4];
  double  corr;
}
n_tupel;


typedef struct
{
  int    	p1;	       	/* point number of master point */
  int    	n;	       	/* # of candidates */
  int    	*p2;	       	/* point numbers of candidates (n elements) */
  double	*corr;	       	/* feature based correlation coefficient */
  double	*dist;	       	/* distance perpendicular to epipolar line */
}
correspond;	       	/* correspondence candidates */


void quicksort_target_y (target *pix, int num);
void qs_target_y (target *pix, int left, int right);

void quicksort_coord2d_x (coord_2d *crd, int num);
void qs_coord2d_x (coord_2d	*crd, int left, int right);

void quicksort_con (n_tupel	*con, int num);
void qs_con (n_tupel *con, int left, int right);


n_tupel *correspondences (frame *frm, coord_2d **corrected, 
    volume_par *vpar, control_par *cpar, Calibration **calib,
    int match_counts[]);


/* Optional limit on the number of match candidates kept for each target in
   each other camera. There is none by default. It bounds the memory and the
   run time of dense scenes, at the price of possibly losing matches: the best
   candidates are kept, and optv_last_warning() tells when some were dropped. 
   0 means no limit. Otherwise it is at least 2, because a target left with one
   candidate would be taken for an unambiguous match. */
void set_candidate_limit(int limit);
int get_candidate_limit(void);

/* What the last call of match_pairs() or correspondences() found, as a help in
   choosing the limit. A search is of one target in one other camera. */
typedef struct {
    int limit;           /* in effect during the call */
    int searches;        /* number of searches done */
    int truncated;       /* searches that dropped candidates */
    int max_found;       /* most candidates found by a search */
    double total_found;  /* candidates found by all searches together */
} candidate_stats;

const candidate_stats *get_candidate_stats(void);

/* subcomponents of correspondences, may be separately useful. */
int** safely_allocate_target_usage_marks(int num_cams);
int** allocate_target_usage_marks(int num_cams, int max_targets);
void deallocate_target_usage_marks(int** tusage, int num_cams);

int safely_allocate_adjacency_lists(correspond* lists[4][4], int num_cams, 
    int *target_counts);
void deallocate_adjacency_lists(correspond* lists[4][4], int num_cams);

int four_camera_matching(correspond *list[4][4], int base_target_count, 
    double accept_corr, n_tupel *scratch, int scratch_size);
int three_camera_matching(correspond *list[4][4], int num_cams, 
    int *target_counts, double accept_corr, n_tupel *scratch, int scratch_size,
    int** tusage);
int consistent_pair_matching(correspond *list[4][4], int num_cams, 
    int *target_counts, double accept_corr, n_tupel *scratch, int scratch_size,
    int** tusage);

int match_pairs(correspond *list[4][4], coord_2d **corrected, 
    frame *frm, volume_par *vpar, control_par *cpar, Calibration **calib);

#endif
