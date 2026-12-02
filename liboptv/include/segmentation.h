/*  Objects related to calibration: exterior and interior parameters, glass
    parameters. A Calibration object to rule them all and find them. 

    References:
    [1] Th. Dracos (editor). Three-Dimensional Velocity and Vorticity Measuring
        and Image Analysis Techniques. Kluwer Academic Publishers. 1996. 
        pp.165-168
*/

#ifndef SEGMENTATION_H
#define SEGMENTATION_H

#include "tracking_frame_buf.h"
#include "parameters.h" 
#include "optv_mem.h"
#include <stdlib.h>


typedef struct
{
  int 	pos, status;
  int	xmin, xmax, ymin, ymax;
  int   n, sumg;
  double  x, y;
  int   unr, touch[4], n_touch;	/* unified with target unr, touching ... */
}
peak;



/* peak_fit() and targ_rec() can't know the size of pix[]: they write as many
   targets as they find. The _n variants are told it, the _alloc ones allocate. */
OPTV_DEPRECATED("can't know the size of pix[]; use peak_fit_n() or "
    "peak_fit_alloc()")
int peak_fit(unsigned char *img, target_par *targ_par, 
    int xmin, int xmax, int ymin, int ymax, control_par *cpar, int num_cam, 
    target pix[]); 
int peak_fit_n(unsigned char *img, target_par *targ_par, 
    int xmin, int xmax, int ymin, int ymax, control_par *cpar, int num_cam, 
    target pix[], int max_targets); 

/* Variants that allocate the output array and have no limit on the number of
   targets (apart from the memory budget, see optv_mem.h). They return -1 on
   failure; optv_last_error() then says what to reduce. */
int targ_rec_alloc (unsigned char *img, target_par *targ_par, int xmin, 
    int xmax, int ymin, int ymax, control_par *cpar, int num_cam, target **pix);
int peak_fit_alloc (unsigned char *img, target_par *targ_par, int xmin, 
    int xmax, int ymin, int ymax, control_par *cpar, int num_cam, target **pix);

void check_touch (peak *tpeak, int p1, int p2);

OPTV_DEPRECATED("can't know the size of pix[]; use targ_rec_n() or "
    "targ_rec_alloc()")
int targ_rec (unsigned char *img, target_par *targ_par, int xmin, 
int xmax, int ymin, int ymax, control_par *cpar, int num_cam, target pix[]);
int targ_rec_n (unsigned char *img, target_par *targ_par, int xmin, 
    int xmax, int ymin, int ymax, control_par *cpar, int num_cam, target pix[],
    int max_targets);
    

#endif

