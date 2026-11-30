/*  Unit tests for functions related to finding calibration parameters. Uses
    the Check framework: http://check.sourceforge.net/

    To run it, type "make verify" when in the src/build/
    after installing the library.

    If that doesn't run the tests, use the Check tutorial:
    http://check.sourceforge.net/doc/check_html/check_3.html
*/

#include <check.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <math.h>

#include "calibration.h"
#include "vec_utils.h"
#include "parameters.h"
#include "imgcoord.h"
#include "trafo.h"
#include "correspondences.h"

START_TEST(test_qs_target_y)
{
    target test_pix[] = {
        {0, 0.0, -0.2, 5, 1, 2, 10, -999},
        {6, 0.2, 0.0, 10, 8, 1, 20, -999},
        {3, 0.2, 0.8, 10, 3, 3, 30, -999},
        {4, 0.4, -1.1, 10, 3, 3, 40, -999},
        {1, 0.7, -0.1, 10, 3, 3, 50, -999},
        {7, 1.2, 0.3, 10, 3, 3, 60, -999},
        {5, 10.4, 0.1, 10, 3, 3, 70, -999}
    };

    /* sorting test_pix vertically by 'y' */
    qs_target_y (test_pix, 0, 6);

    /* first point should be -1.1 and the last 0.8 */
    fail_unless (fabs(test_pix[0].y + 1.1) < 1E-6);
    fail_unless (fabs(test_pix[1].y + 0.2) < 1E-6);
    fail_unless (fabs(test_pix[6].y - 0.8) < 1E-6);
}
END_TEST

START_TEST(test_quicksort_target_y)
{
    int num; 
    target test_pix[] = {
        {0, 0.0, -0.2, 5, 1, 2, 10, -999},
        {6, 0.2, 0.0, 10, 8, 1, 20, -999},
        {3, 0.2, 0.8, 10, 3, 3, 30, -999},
        {4, 0.4, -1.1, 10, 3, 3, 40, -999},
        {1, 0.7, -0.1, 10, 3, 3, 50, -999},
        {7, 1.2, 0.3, 10, 3, 3, 60, -999},
        {5, 10.4, 0.1, 10, 3, 3, 70, -999}
    };
    
    /* sorting test_pix vertically by 'y' */
    num = sizeof(test_pix)/sizeof(test_pix[0]);
    quicksort_target_y (test_pix, num);

    /* first point should be -1.1 and the last 0.8 */
    fail_unless (fabs(test_pix[0].y + 1.1) < 1E-6);
    fail_unless (fabs(test_pix[1].y + 0.2) < 1E-6);
    fail_unless (fabs(test_pix[num-1].y - 0.8) < 1E-6);
    

    
}
END_TEST

START_TEST(test_quicksort_coord2d_x)
{
    			   
    int num = 7; /* length of the test_crd */

    /* coord_2d is int pnr, double x,y */
    coord_2d test_crd[] = {
        {0, 0.0, 0.0},
        {6, 0.1, 0.1}, /* best candidate, right on the diagonal */
        {3, 0.2, -0.8},
        {4, -0.4, -1.1},
        {1, 0.7, -0.1},
        {7, 1.2, 0.3},
        {5, 10.4, 0.1}
    };

    quicksort_coord2d_x(test_crd, num);
   
    /* first point should be -0.4 and the last 10.4 */
    fail_unless (fabs(test_crd[0].x + 0.4) < 1E-6);
    fail_unless (fabs(test_crd[1].x - 0.0) < 1E-6);
    fail_unless (fabs(test_crd[num-1].x - 10.4) < 1E-6);	
}
END_TEST

START_TEST(test_quicksort_con)
{
    			   
    int i, num = 3; /* length of the test_crd */
    
    n_tupel test_con[] = {
        {{0, 1, 2, 3}, 0.1},
        {{0, 1, 2, 3}, 0.2},
        {{0, 1, 2, 3}, 0.15}
    };

    quicksort_con(test_con, num);

   
    /* first point should be -0.4 and the last 10.4 */
    fail_unless (fabs(test_con[0].corr - 0.2) < 1E-6);
    fail_unless (fabs(test_con[2].corr - 0.1) < 1E-6);
   
	
}
END_TEST

/* Tests of correspondence components and full process using dummy data */

void read_all_calibration(Calibration *calib[4], control_par *cpar) {
    char ori_tmpl[] = "testing_fodder/cal/sym_cam%d.tif.ori";
    char added_name[] = "testing_fodder/cal/cam1.tif.addpar";
    char ori_name[40];
    int cam;
    
    for (cam = 0; cam < cpar->num_cams; cam++) {
        sprintf(ori_name, ori_tmpl, cam + 1);
        calib[cam] = read_calibration(ori_name, added_name, NULL);
    }
}

/* generate_test_set() generates data for targets on 4 cameras. The targets
 * Are organized on a 4x4 grid, 10mm apart.
 */
frame *generate_test_set(Calibration *calib[4], control_par *cpar, 
    volume_par *vpar)
{
    int cam, cpt_horz, cpt_vert, cpt_ix;
    target *targ;
    vec3d tmp;
    frame *frm = (frame *) malloc(sizeof(frame));
    
    /* Four cameras on 4 quadrants looking down into a calibration target.
       Calibration taken from an actual experimental setup */
    frame_init(frm, cpar->num_cams, 16);
    
    for (cam = 0; cam < cpar->num_cams; cam++) {
        frm->num_targets[cam] = 16;
        
        /* Construct a scene representing a calibration target, generate
           tergets for it, then use them to reconstruct correspondences. */
        for (cpt_horz = 0; cpt_horz < 4; cpt_horz++) {
            for (cpt_vert = 0; cpt_vert < 4; cpt_vert++) {
                cpt_ix = cpt_horz*4 + cpt_vert;
                if (cam % 2) cpt_ix = 15 - cpt_ix; /* Avoid symmetric case */
                
                targ = &(frm->targets[cam][cpt_ix]);
                targ->pnr = cpt_ix;
                
                vec_set(tmp, cpt_vert * 10, cpt_horz * 10, 0);
                if (cpt_ix == 0){
                    printf("cam %d, cpt %d: %f %f %f\n", cam, cpt_ix, tmp[0], tmp[1], tmp[2]);
                }
                img_coord(tmp, calib[cam], cpar->mm, &(targ->x), &(targ->y));
                if (cpt_ix == 0){
                    printf("cam %d, cpt %d: %f %f\n", cam, cpt_ix, targ->x, targ->y);
                }
                metric_to_pixel(&(targ->x), &(targ->y), targ->x, targ->y, cpar);
                if (cpt_ix == 0){
                    printf("cam %d, cpt %d: %f %f\n", cam, cpt_ix, targ->x, targ->y);
                }
                /* These values work in check_epi, so used here too */
                targ->n = 25;
                targ->nx = targ->ny = 5;
                targ->sumg = 10;
            }
        }
    }
    return frm;
}

/*  correct_frame() performs the transition from pixel to metric to flat 
    coordinates and x-sorting as required by the correspondence code.
    
    Arguments:
    frame *frm - target information for all cameras.
    control_par *cpar - parameters of image size, pixel size etc.
    tol - tolerance parameter for iterative flattening phase, see 
        trafo.h:correct_brown_affine_exact().
*/
coord_2d **correct_frame(frame *frm, Calibration *calib[], control_par *cpar, 
    double tol) 
{
    coord_2d **corrected;
    int cam, part;
    
    corrected = (coord_2d **) malloc(cpar->num_cams * sizeof(coord_2d *));
    for (cam = 0; cam < cpar->num_cams; cam++) {
        corrected[cam] = (coord_2d *) malloc(
            frm->num_targets[cam] * sizeof(coord_2d));
        if (corrected[cam] == NULL) {
            /* roll back allocations and fail */
            for (cam -= 1; cam >= 0; cam--) free(corrected[cam]);
            free(corrected);
            return NULL;
        }
        
        for (part = 0; part < frm->num_targets[cam]; part++) {
            pixel_to_metric(&corrected[cam][part].x, &corrected[cam][part].y,
                          frm->targets[cam][part].x, frm->targets[cam][part].y,
                          cpar);
            
            dist_to_flat(corrected[cam][part].x, corrected[cam][part].y,
                calib[cam], &corrected[cam][part].x, &corrected[cam][part].y,
                tol);
        
            corrected[cam][part].pnr = frm->targets[cam][part].pnr;
        }
        
        /* This is expected by find_candidate() */
        quicksort_coord2d_x(corrected[cam], frm->num_targets[cam]);
    }
    return corrected;
}

START_TEST(test_pairwise_matching)
{
    frame *frm;
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    correspond *list[4][4];
    coord_2d **corrected;
    int cam, subcam, part, cand, correct_pnr;
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    
    /* Cameras are at so high angles that opposing cameras don't see each other
       in the normal air-glass-water setting. */
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
    
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);

    printf("frame generated\n");
    printf("%f %f %d\n", frm->targets[0][0].x, frm->targets[0][0].y, frm->targets[0][0].pnr);
    printf("%f %f %d\n", frm->targets[1][0].x, frm->targets[1][0].y, frm->targets[1][0].pnr);
    
    corrected = correct_frame(frm, calib, cpar, 0.0001);
    safely_allocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    
    match_pairs(list, corrected, frm, vpar, cpar, calib);
    
    /* Well, I guess we should at least check that each target has the 
       real matches as candidates, as a sample check. */
    for (cam = 0; cam < cpar->num_cams - 1; cam++) {
        for (subcam = cam + 1; subcam < cpar->num_cams; subcam++) {
            for (part = 0; part < frm->num_targets[cam]; part++) {
                
                /* Complications here:
                   1. target numbering scheme alternates.
                   2. Candidte 'pnr' is an index into the x-sorted array, not
                      the original pnr.
                */
                if ((subcam - cam) % 2 == 0) {
                    correct_pnr = corrected[cam][list[cam][subcam][part].p1].pnr;
                } else {
                    correct_pnr = 15 - corrected[cam][list[cam][subcam][part].p1].pnr;
                }
                
                for (cand = 0; cand < list[cam][subcam][part].n; cand++) {
                    if (corrected[subcam][list[cam][subcam][part].p2[cand]].pnr == correct_pnr) break;
                }
                fail_if(cand == list[cam][subcam][part].n);
            }
        }
    }
    
    /* Clean up */
    for (cam = 0; cam < cpar->num_cams; cam++) 
        free(corrected[cam]);
    free(corrected);
    deallocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
}
END_TEST

START_TEST(test_four_camera_matching)
{
    frame *frm;
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    correspond *list[4][4];
    coord_2d **corrected;
    n_tupel *con;
    int cam, matched;
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    
    /* Cameras are at so high angles that opposing cameras don't see each other
       in the normal air-glass-water setting. */
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
    
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);

    corrected = correct_frame(frm, calib, cpar, 0.0001);
    safely_allocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    match_pairs(list, corrected, frm, vpar, cpar, calib);
    
    con = (n_tupel *) malloc(16*sizeof(n_tupel));
    matched = four_camera_matching(list, 16, 1., con, 16);

    fail_unless(matched == 16);
    
    /* Clean up */
    for (cam = 0; cam < cpar->num_cams; cam++) 
        free(corrected[cam]);
    deallocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    free(con);
}
END_TEST

START_TEST(test_three_camera_matching)
{
    /* the overall setup is the same as the 4-camera test, with the following
       changes: targets are darkenned in one camera to get 3*16 triplets;
       one target is marked as used to reduce it to 15 trips.*/
    frame *frm;
    target *targ;
    
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    
    correspond *list[4][4];
    coord_2d **corrected;
    n_tupel *con;
    int **tusage;
    
    int cam, matched, part;
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
    
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);
    
    /* Darken cam 2 below acceptance.*/
    for (part = 0; part < frm->num_targets[1]; part++) {
        targ = &(frm->targets[1][part]);
        targ->n = 0;
        targ->nx = targ->ny = 0;
        targ->sumg = 0;
    }

    corrected = correct_frame(frm, calib, cpar, 0.0001);
    safely_allocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    match_pairs(list, corrected, frm, vpar, cpar, calib);
    
    con = (n_tupel *) malloc(4*16*sizeof(n_tupel));
    tusage = safely_allocate_target_usage_marks(cpar->num_cams, 16);
    
    /* high accept corr bcz of closeness to epipolar lines. */
    matched = three_camera_matching(list, 4, frm->num_targets, 100000., con, 
        4*16, tusage);
    
    fail_unless(matched == 16);
    
    /* Clean up */
    for (cam = 0; cam < cpar->num_cams; cam++) 
        free(corrected[cam]);
    deallocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    deallocate_target_usage_marks(tusage, cpar->num_cams);
    free(con);
    free(vpar);
    free_control_par(cpar);
}
END_TEST

START_TEST(test_two_camera_matching)
{
    /* the overall setup is the same as the 4-camera test, with the following
       changes: targets are darkenned in two cameras to get 16 pairs. */
    frame *frm;
    target *targ;
    
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    
    correspond *list[4][4];
    coord_2d **corrected;
    n_tupel *con;
    int **tusage;
    
    int cam, matched, part;
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
    vpar->Zmin_lay[0] = -1;
    vpar->Zmin_lay[1] = -1;
    vpar->Zmax_lay[0] = 1;
    vpar->Zmax_lay[1] = 1;
    
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);
    
    cpar->num_cams = 2;
    corrected = correct_frame(frm, calib, cpar, 0.0001);
    safely_allocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    match_pairs(list, corrected, frm, vpar, cpar, calib);
    
    con = (n_tupel *) malloc(4*16*sizeof(n_tupel));
    tusage = safely_allocate_target_usage_marks(cpar->num_cams, 16);
    
    /* high accept corr bcz of closeness to epipolar lines. */
    matched = consistent_pair_matching(list, 2, frm->num_targets, 10000., con, 
        4*16, tusage);
    
    fail_unless(matched == 16);
    
    /* Clean up */
    for (cam = 0; cam < cpar->num_cams; cam++) 
        free(corrected[cam]);
    deallocate_adjacency_lists(list, cpar->num_cams, frm->num_targets);
    deallocate_target_usage_marks(tusage, cpar->num_cams);
    free(con);
    free(vpar);
    free_control_par(cpar);
}
END_TEST

START_TEST(test_correspondences)
{
    frame *frm;
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    coord_2d **corrected;
    n_tupel *con;
    int cam, match_counts[4];
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    
    /* Cameras are at so high angles that opposing cameras don't see each other
       in the normal air-glass-water setting. */
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
        
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);
    corrected = correct_frame(frm, calib, cpar, 0.0001);
    con = correspondences(frm, corrected, vpar, cpar, calib, match_counts);
    
    /* The example set is built to have all 16 quadruplets. */
    fail_unless(match_counts[0] == 16);
    fail_unless(match_counts[1] == 0);
    fail_unless(match_counts[2] == 0);
    fail_unless(match_counts[3] == 16); /* last elemnt is the sum of matches */
}
END_TEST


START_TEST(test_correspondences_memory_budget)
{
    /* When the memory budget is too small, correspondences() returns NULL
       with an explanatory error, and gives all its reservations back. */
    frame *frm;
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    coord_2d **corrected;
    n_tupel *con;
    int match_counts[4];
    size_t reserved_before = optv_mem_reserved();
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);
    corrected = correct_frame(frm, calib, cpar, 0.0001);
    
    optv_clear_error();
    optv_set_memory_limit(1000);
    con = correspondences(frm, corrected, vpar, cpar, calib, match_counts);
    optv_set_memory_limit(0);
    
    fail_unless(con == NULL);
    fail_unless(strstr(optv_last_error(), "memory") != NULL);
    fail_unless(optv_mem_reserved() == reserved_before);
    optv_clear_error();
    
    /* and with the default budget the same data is matched and balanced. */
    con = correspondences(frm, corrected, vpar, cpar, calib, match_counts);
    fail_unless(con != NULL);
    fail_unless(match_counts[3] == 16);
    fail_unless(optv_mem_reserved() == reserved_before);
    free(con);
}
END_TEST

START_TEST(test_candidate_limit)
{
    frame *frm;
    Calibration *calib[4];
    volume_par *vpar;
    control_par *cpar;
    coord_2d **corrected;
    correspond *full[4][4], *lim[4][4];
    int limit, c1, c2, i, j, k, better, kept, checked = 0;
    const candidate_stats *st = get_candidate_stats();
    size_t reserved_before = optv_mem_reserved();
    
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);
    fail_if((vpar = read_volume_par("testing_fodder/parameters/criteria.par"))==0);
    cpar->mm->n2[0] = 1.0001;
    cpar->mm->n3 = 1.0001;
    read_all_calibration(calib, cpar);
    frm = generate_test_set(calib, cpar, vpar);
    corrected = correct_frame(frm, calib, cpar, 0.0001);
    vpar->eps0 = 100.; /* everything is a candidate */
    
    /* Give targets different grades, else any choice is as good. */
    for (c1 = 0; c1 < 4; c1++) for (i = 0; i < 16; i++)
        frm->targets[c1][i].sumg = 10 + (7*i) % 16;
    
    set_candidate_limit(1);
    fail_unless(get_candidate_limit() == 2, "1 fakes unambiguous matches");
    set_candidate_limit(-5);
    fail_unless(get_candidate_limit() == 0);
    
    safely_allocate_adjacency_lists(full, 4, frm->num_targets);
    fail_unless(match_pairs(full, corrected, frm, vpar, cpar, calib));
    fail_unless(st->searches == 16*6 && st->truncated == 0);
    fail_unless(st->max_found > 4);
    fail_unless(optv_last_warning()[0] == '\0');
    
    for (limit = 2; limit <= 4; limit++) {
        set_candidate_limit(limit);
        safely_allocate_adjacency_lists(lim, 4, frm->num_targets);
        fail_unless(match_pairs(lim, corrected, frm, vpar, cpar, calib));
        fail_unless(st->truncated > 0 && st->limit == limit);
        fail_unless(optv_last_warning()[0] != '\0');
        
        for (c1 = 0; c1 < 3; c1++) for (c2 = c1 + 1; c2 < 4; c2++) 
        for (i = 0; i < 16; i++) {
            correspond *f = &full[c1][c2][i], *l = &lim[c1][c2][i];
            fail_unless(l->n == (f->n < limit ? f->n : limit));
            
            /* Exactly those with fewer than `limit` better ones are kept. */
            for (j = 0; j < f->n; j++) {
                better = kept = 0;
                for (k = 0; k < f->n; k++)
                    better += f->corr[k]*f->dist[j] > f->corr[j]*f->dist[k] ||
                        (f->corr[k]*f->dist[j] == f->corr[j]*f->dist[k] && 
                         f->p2[k] < f->p2[j]);
                for (k = 0; k < l->n; k++)
                    kept += l->p2[k] == f->p2[j] && l->corr[k] == f->corr[j]
                        && l->dist[k] == f->dist[j];
                fail_unless(kept == (better < limit));
                checked++;
            }
            for (k = 1; k < l->n; k++) fail_unless(l->p2[k-1] < l->p2[k]);
        }
        deallocate_adjacency_lists(lim, 4, frm->num_targets);
    }
    fail_unless(checked > 100);
    
    /* A limit that is just enough drops nothing and doesn't warn. */
    set_candidate_limit(st->max_found);
    safely_allocate_adjacency_lists(lim, 4, frm->num_targets);
    fail_unless(match_pairs(lim, corrected, frm, vpar, cpar, calib));
    fail_unless(st->truncated == 0 && optv_last_warning()[0] == '\0');
    deallocate_adjacency_lists(lim, 4, frm->num_targets);
    
    /* Without a limit again: no leftover warning or statistics. */
    set_candidate_limit(0);
    deallocate_adjacency_lists(full, 4, frm->num_targets);
    safely_allocate_adjacency_lists(full, 4, frm->num_targets);
    fail_unless(match_pairs(full, corrected, frm, vpar, cpar, calib));
    fail_unless(st->truncated == 0 && optv_last_warning()[0] == '\0');
    deallocate_adjacency_lists(full, 4, frm->num_targets);
    fail_unless(optv_mem_reserved() == reserved_before);
}
END_TEST

START_TEST(test_auto_memory_limit)
{
    const size_t MB = 1024*1024, NONE = (size_t) -1;
    size_t held;
    
    /* Idle machine: 75% of physical. Busy one: what is available, except for
       10% of physical that is left free. */
    fail_unless(optv_auto_limit(16000*MB, 15000*MB, 0) == 12000*MB);
    fail_unless(optv_auto_limit(16000*MB, 4000*MB, 0) == 2400*MB);
    /* What we hold is not available, but it's ours: not charged twice. */
    fail_unless(optv_auto_limit(16000*MB, 2000*MB, 2000*MB) == 2400*MB);
    /* Small problems always run, small meaning relative to small machines. */
    fail_unless(optv_auto_limit(16000*MB, 1*MB, 0) == 256*MB);
    fail_unless(optv_auto_limit(400*MB, 1*MB, 0) == 100*MB);
    /* Unknowns */
    fail_unless(optv_auto_limit(16000*MB, NONE, 0) == 12000*MB);
    fail_unless(optv_auto_limit(0, 4000*MB, 0) == 3600*MB);
    fail_unless(optv_auto_limit(0, NONE, 0) == NONE);
    
    /* The margin stays when the limit is updated again and again while memory
       fills up, even if each reservation really takes 5% more than it says. */
    for (held = 0; held + 10*MB <= optv_auto_limit(16000*MB, 
        4000*MB - held/100*105, held); held += 10*MB);
    fail_unless(held/100*105 >= 2300*MB);
    fail_unless(held/100*105 <= 2420*MB, "margin eroded: %d MB taken", 
        (int) (held/100*105/MB));
    
    /* The actual machine */
    optv_set_memory_limit(0);
    fail_unless(optv_available_memory() > 0);
    fail_unless(optv_available_memory() <= optv_physical_memory());
    fail_unless(optv_mem_check(1000, "", ""));
    fail_unless(!optv_mem_check(optv_physical_memory(), "", ""));
    optv_clear_error();
    /* The user's limit overrides free memory. */
    optv_set_memory_limit(2*optv_physical_memory());
    fail_unless(optv_mem_check(optv_physical_memory(), "", ""));
    optv_set_memory_limit(0);
}
END_TEST

/* The four-camera search as it was before its loops were reordered for speed,
   with which the present one must agree. */
static int reference_four_camera_matching(correspond *list[4][4], int base_target_count, 
    double accept_corr, n_tupel *scratch, int scratch_size) 
{
    int i, j, k, l, m, n, o; /* Target counters */
    int p1, p2, p3, p4, p31, p41, p42; /* target pointers */
    int matched = 0;
    double corr;
    
    for (i = 0; i < base_target_count; i++) {
      p1 = list[0][1][i].p1;
      for (j=0; j<list[0][1][i].n; j++)
        for (k=0; k<list[0][2][i].n; k++)
          for (l=0; l<list[0][3][i].n; l++)
        {
          p2 = list[0][1][i].p2[j];
          p3 = list[0][2][i].p2[k];
          p4 = list[0][3][i].p2[l];
          for (m=0; m<list[1][2][p2].n; m++) {
            p31 = list[1][2][p2].p2[m];
            if (p3 != p31) continue;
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
          } /* target loops */
        } /* Other camera loops*/
    } /* 1st camera targets*/
    return matched;
}

static int pick(int n) { return (int) (rand() / (RAND_MAX + 1.0) * n); }

START_TEST(test_four_camera_matching_unchanged)
{
    /* Same cliques, same grades, same order (hence the same when the buffer 
       fills up) as the reference, on many random adjacency lists. */
    enum { MAXT = 12, MAXOUT = 30000 };
    correspond *list[4][4], *item;
    int counts[4], c1, c2, i, k, t, trial, size, expected, found;
    int total = 0, filled = 0, nonempty = 0;
    double accept;
    n_tupel *a = (n_tupel *) malloc(MAXOUT * sizeof(n_tupel));
    n_tupel *b = (n_tupel *) malloc(MAXOUT * sizeof(n_tupel));
    
    srand(42);
    for (trial = 0; trial < 3000; trial++) {
        for (c1 = 0; c1 < 4; c1++) counts[c1] = 1 + pick(MAXT);
        k = 1 + pick(10); /* density, in tenths */
        
        safely_allocate_adjacency_lists(list, 4, counts);
        for (c1 = 0; c1 < 3; c1++) for (c2 = c1 + 1; c2 < 4; c2++) {
            for (i = 0; i < counts[c1]; i++) {
                item = &list[c1][c2][i];
                item->p1 = i;
                item->p2 = (int *) malloc(MAXT * sizeof(int));
                item->corr = (double *) malloc(MAXT * sizeof(double));
                item->dist = (double *) malloc(MAXT * sizeof(double));
                for (t = 0; t < counts[c2]; t++) {
                    if (pick(10) >= k) continue;
                    item->p2[item->n] = t;
                    item->corr[item->n] = 1 + pick(1000)/7.;
                    item->dist[item->n] = 0.01 + pick(1000)/900.;
                    item->n++;
                }
                fail_unless(optv_mem_reserve(
                    item->n*(sizeof(int) + 2*sizeof(double)), "", ""));
            }
        }
        
        accept = (trial % 3 == 0) ? 0. : 50. + pick(200);
        size = (trial % 2 == 0) ? MAXOUT : 1 + pick(40);
        memset(a, 0, MAXOUT * sizeof(n_tupel));
        memset(b, 0, MAXOUT * sizeof(n_tupel));
        expected = reference_four_camera_matching(list, counts[0], accept, a, size);
        found = four_camera_matching(list, counts[0], accept, b, size);
        
        fail_unless(found == expected, "trial %d: %d instead of %d", trial, 
            found, expected);
        fail_unless(memcmp(a, b, MAXOUT * sizeof(n_tupel)) == 0, 
            "trial %d differs", trial);
        total += found;
        nonempty += (found > 0);
        filled += (found == size);
        deallocate_adjacency_lists(list, 4, counts);
    }
    /* That the above did test something */
    fail_unless(nonempty > 1000 && nonempty < 3000 && filled > 100 && 
        total > 100000, "%d %d %d", nonempty, filled, total);
    free(a);
    free(b);
}
END_TEST

Suite* corresp_suite(void) {
    Suite *s = suite_create ("Testing correspondences");

    TCase *tc = tcase_create ("qs target y");
    tcase_add_test(tc, test_qs_target_y);
    suite_add_tcase (s, tc);

    tc = tcase_create ("quicksort_target_y");
    tcase_add_test(tc, test_quicksort_target_y);
    suite_add_tcase (s, tc);

    tc = tcase_create ("quicksort_coord2d_x");
    tcase_add_test(tc, test_quicksort_coord2d_x);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("quicksort_con");
    tcase_add_test(tc, test_quicksort_con);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Calibration target correspondences");
    tcase_add_test(tc, test_correspondences);
    tcase_add_test(tc, test_correspondences_memory_budget);
    tcase_add_test(tc, test_candidate_limit);
    tcase_add_test(tc, test_auto_memory_limit);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Pairwise matching");
    tcase_add_test(tc, test_pairwise_matching);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("four camera matching");
    tcase_add_test(tc, test_four_camera_matching);
    tcase_add_test(tc, test_four_camera_matching_unchanged);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Three camera matching");
    tcase_add_test(tc, test_three_camera_matching);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Two camera matching");
    tcase_add_test(tc, test_two_camera_matching);
    suite_add_tcase (s, tc);

    return s;
}

int main(void) {
    int number_failed;
    Suite *s = corresp_suite();
    SRunner *sr = srunner_create (s);
    srunner_run_all (sr, CK_ENV);
    number_failed = srunner_ntests_failed (sr);
    srunner_free (sr);
    return (number_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
