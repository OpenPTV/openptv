/* Definitions for tracking routines. */

#ifndef TRACK_H
#define TRACK_H

#include "tracking_frame_buf.h"
#include "parameters.h"
#include "trafo.h"
#include "tracking_run.h"
#include "vec_utils.h"
#include "imgcoord.h"
#include "multimed.h"
#include "orientation.h"
#include "calibration.h"

/* The buffer space required for this algorithm:
 
 MAX_CANDS is the max number of candidates sought in search volume for next
 link, by default. set_track_candidates() changes it, up to TRACK_CANDS_MAX.
 */
#define TR_BUFSPACE 4
#define TR_MAX_CAMS 4
/* Not a limit, kept for code that refers to it: the usual initial capacity of
   frame buffers, for tr_new(). */
#define MAX_TARGETS 20000
#define MAX_CANDS 4         // max candidates, nearest neighbours
#define TRACK_CANDS_MAX 64
#define ADD_PART 3          // search region 3 pix around a particle

typedef struct /* struct for what was found to corres */
{
 int ftnr, freq, whichcam[TR_MAX_CAMS];
}
foundpix;

int candsearch_in_pix(target  next[], int num_targets, double x, double y,
    double dl, double dr, double du, double dd, int p[4], control_par *cpar);
int candsearch_in_pix_rest(target  next[], int num_targets, double x, double y,
    double dl, double dr, double du, double dd, int p[], control_par *cpar);
int sort_candidates_by_freq (foundpix item[16], int num_cams);
int candsearch_nearest(target next[], int num_targets, double x, double y,
    double dl, double dr, double du, double dd, int p[], int num_cands,
    control_par *cpar);
int sort_candidates(foundpix item[], int num_cams, int num_cands);

/* How many of the particles nearest to the predicted position are considered 
   for a link, in each camera (trackcorr_c_loop, trackback_c) or in space 
   (track3d_loop). The default is MAX_CANDS. Where the search region holds more
   particles than that, the right one may be left out. Returns 0, changing 
   nothing, unless the number is 1 to TRACK_CANDS_MAX. */
int set_track_candidates(int num_cands);
int get_track_candidates(void);
void searchquader(vec3d point, double xr[4], double xl[4], double yd[4], \
    double yu[4], track_par *tpar, control_par *cpar, Calibration **cal);
void predict(vec2d a, vec2d b, vec2d c);
void search_volume_center_moving(vec3d prev_pos, vec3d curr_pos, vec3d output);
int pos3d_in_bounds(vec3d pos, track_par *bounds);
void det_lsq_3d (Calibration *cals, mm_np mm, vec2d v[], double *Xp, \
    double *Yp, double *Zp, int num_cams);
void sort(int n, float a[], int b[]);
void angle_acc(vec3d start, vec3d pred, vec3d cand, double *angle, double *acc);
void reset_foundpix_array(foundpix *arr, int arr_len, int num_cams);
void copy_foundpix_array(foundpix *dest, foundpix *src, int arr_len, \
    int num_cams);
void point_to_pixel (vec2d v1, vec3d point, Calibration *cal, control_par *cpar);

/* These return 0 (trackback_c: a negative number) if memory ran out, or a file
   can't be read or written, see optv_last_error(). The run must then be
   restarted to be used again. */
int track_forward_start(tracking_run *tr);
int trackcorr_c_loop (tracking_run *run_info, int step);
int trackcorr_c_finish(tracking_run *run_info, int step);
double trackback_c(tracking_run *run_info);

/* add_particle() inserts a particle at a given position to the end of the 
 * frame, along with associated targets.
 * 
 * Arguments:
 * frame *frm - the frame to store the particle.
 * vec3d pos - position of inserted particle in the global coordinates.
 * int cand_inds[][MAX_CANDS] - indices of candidate targets for association
 *    with this particle.
 */
int add_particle(frame *frm, vec3d pos, int cand_inds[][MAX_CANDS]);

#endif
