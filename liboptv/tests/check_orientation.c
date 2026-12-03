/*  Unit tests for functions related to finding calibration parameters. Uses
    the Check framework: http://check.sourceforge.net/

    To run it, type "make verify" when in the src/build/
    after installing the library.

    If that doesn't run the tests, use the Check tutorial:
    http://check.sourceforge.net/doc/check_html/check_3.html
*/

#include <check.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <math.h>

#include "orientation.h"
#include "calibration.h"
#include "vec_utils.h"
#include "parameters.h"
#include "imgcoord.h"
#include "sortgrid.h"
#include "trafo.h"

#define RO 200./M_PI


START_TEST(test_file_reading)
{
    // Test file existence first
    FILE *f1 = fopen("testing_fodder/cal/calblock.txt", "r");
    fail_if(f1 == NULL, "Cannot open calblock.txt");
    if (f1) fclose(f1);

    FILE *f2 = fopen("testing_fodder/parameters/man_ori.par", "r");
    fail_if(f2 == NULL, "Cannot open man_ori.par");
    if (f2) fclose(f2);

    // Test basic file reading
    vec3d fix4[4];
    int nfix = read_man_ori_fix(fix4, "testing_fodder/cal/calblock.txt",
                               "testing_fodder/parameters/man_ori.par", 0);
    
    printf("read_man_ori_fix returned: %d\n", nfix);
    fail_if(nfix == 0, "read_man_ori_fix failed completely");
}
END_TEST

START_TEST(test_calblock_content)
{
    int num_fix;
    vec3d *fix = read_calblock(&num_fix, "testing_fodder/cal/calblock.txt");
    fail_if(fix == NULL, "read_calblock failed");
    if (fix) {
        printf("Number of points in calblock: %d\n", num_fix);
        free(fix);
    }
}
END_TEST

START_TEST(test_raw_orient)
{
    /* a copy of test_sortgrid */

    Calibration *cal, *org_cal;
    control_par *cpar;
    vec3d fix4[4], pos;
    target pix4[4];
    int nfix, i;
    int eps, correct_eps = 25;
    double xp, yp;
    
    
    nfix = read_man_ori_fix(fix4, "testing_fodder/cal/calblock.txt",
                                    "testing_fodder/parameters/wrong_man_ori.par", 0);
    fail_unless(nfix == 0);                                
                                    
    
    /* read 4 points manually selected from the calibration file */
    nfix = read_man_ori_fix(fix4, "testing_fodder/cal/calblock.txt",
                                    "testing_fodder/parameters/man_ori.par", 0);
    fail_unless(nfix == 4);
    fail_unless(fix4[3][2] == 8.0);
    
    /* read the orientation and the parameters */
    char ori_file[] = "testing_fodder/cal/cam1.tif.ori";
    char add_file[] = "testing_fodder/cal/cam1.tif.addpar";

    fail_if((cal = read_calibration(ori_file, add_file, NULL)) == 0);
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);

    /* fake the pix points by back-projection */
    for (i=0; i<nfix; i++){
        vec_set(pos, fix4[i][0], fix4[i][1], fix4[i][2]);
        img_coord (pos, cal, cpar->mm, &xp, &yp);
        metric_to_pixel (&(pix4[i].x), &(pix4[i].y), xp, yp, cpar);
    }

    fail_if((org_cal = read_calibration(ori_file, add_file, NULL)) == NULL);

    /* Jigg the fake detections to give raw_orient some challenge. */
    for (i=0; i<nfix; i++){
        pix4[i].x = pix4[i].x + 0.0;
        pix4[i].y = pix4[i].y - 0.1;
    }

    fail_if(raw_orient (cal, cpar, nfix, fix4, pix4) == 0);
    fail_unless (fabs(fabs(cal->ext_par.x0 - org_cal->ext_par.x0) +
            fabs(cal->ext_par.y0 - org_cal->ext_par.y0) +
            fabs(cal->ext_par.z0 - org_cal->ext_par.z0) +
            fabs(cal->ext_par.omega - org_cal->ext_par.omega) +
            fabs(cal->ext_par.phi - org_cal->ext_par.phi) +
            fabs(cal->ext_par.kappa - org_cal->ext_par.kappa)) < 1E-3);
}
END_TEST

START_TEST(test_orient)
{
    /* a copy of test_sortgrid */

    Calibration *cal, *org_cal;
    control_par *cpar;
    orient_par *opar;
    vec3d fix[64], pos;
    target pix[64];
    double sigmabeta[20], nGl, *resi;
    int nfix, i, k=0, pnr, ix, iy, iz, pt_id;
    int eps, correct_eps = 25;
    double xp, yp;
    FILE *fpp;
    
    pt_id = 0;
    for (ix = 0; ix < 4; ix++) {
        for (iy = 0; iy < 4; iy++) {
             for (iz = 0; iz < 4; iz++) {
                vec_set(fix[pt_id], (ix * 10)-60, iy * 5, iz*5);
                pt_id ++;
            }
        } 
    }

    /* read the orientation and the parameters */
    char ori_file[] = "testing_fodder/cal/sym_cam1.tif.ori";
    char add_file[] = "testing_fodder/cal/cam1.tif.addpar";

    fail_if((cal = read_calibration(ori_file, add_file, NULL)) == 0);
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par"))== 0);

    /* fake the pix points by back-projection */
    for (i=0; i<64; i++){
        img_coord (fix[i], cal, cpar->mm, &xp, &yp);
        metric_to_pixel (&(pix[i].x), &(pix[i].y), xp, yp, cpar);
        pix[i].pnr = i;
    }

    /* read orientation parameters */
    fail_if((opar = read_orient_par("testing_fodder/parameters/orient.par"))== 0);
    
    /* perturb the orientation, orient, compare */
    cal->ext_par.x0 -= 15.0;
    cal->ext_par.y0 += 15.0;
    cal->ext_par.z0 -= 15.0;
    cal->ext_par.omega -= 0.5;
    cal->ext_par.phi += 0.5;
    cal->ext_par.kappa += 0.5;
    
    fail_if((resi = orient (cal, cpar, 64, fix, pix, opar, sigmabeta)) == NULL);
    free(resi);
    fail_if((org_cal = read_calibration(ori_file, add_file, NULL)) == NULL);
    fail_unless (fabs(cal->ext_par.x0 - org_cal->ext_par.x0) +
            fabs(cal->ext_par.y0 - org_cal->ext_par.y0) +
            fabs(cal->ext_par.z0 - org_cal->ext_par.z0) +
            fabs(cal->ext_par.omega - org_cal->ext_par.omega) +
            fabs(cal->ext_par.phi - org_cal->ext_par.phi) +
            fabs(cal->ext_par.kappa - org_cal->ext_par.kappa) < 1E-6);

    /* perturb the orientation with internal parameters too*/
    cal->ext_par.x0 -= 15.0;
    cal->ext_par.y0 += 15.0;
    cal->ext_par.z0 -= 15.0;
    cal->ext_par.omega -= 0.5;
    cal->ext_par.phi += 0.5;
    cal->ext_par.kappa += 0.5;
    cal->int_par.cc -= 5;
    cal->int_par.xh += 1.0;
    cal->int_par.yh -= 1.0;
    
    opar->ccflag = 1;
    opar->xhflag = 1;
        
    fail_if((resi = orient (cal, cpar, 64, fix, pix, opar, sigmabeta)) == NULL);
    free(resi);
    fail_unless (fabs(fabs(cal->ext_par.x0 - org_cal->ext_par.x0) +
            fabs(cal->ext_par.y0 - org_cal->ext_par.y0) +
            fabs(cal->ext_par.z0 - org_cal->ext_par.z0) +
            fabs(cal->ext_par.omega - org_cal->ext_par.omega)/180 +
            fabs(cal->ext_par.phi - org_cal->ext_par.phi)/180 +
            fabs(cal->ext_par.kappa - org_cal->ext_par.kappa)/180 - 19.495073)< 1E-6);
    
    free(cal);
    free_control_par(cpar);
}
END_TEST

START_TEST(test_ray_distance_midpoint)
{
    /* Generate simply-oriented skew rays with a known distance and get that
       distance from the distance finding routine. */

    vec3d pos1 = {0., 0., 0.}, dir1 = {1., 0., 0.};
    vec3d pos2 = {0., 0., 1.}, dir2 = {0., 1., 0.};
    vec3d midpoint, skew_midp = {0., 0., 0.5};

    /* Skew rays case: */
    fail_unless(skew_midpoint(pos1, dir1, pos2, dir2, midpoint) == 1.);
    fail_unless(vec_cmp(midpoint, skew_midp));

    /* Intersecting rays case: */
    fail_unless(skew_midpoint(pos1, dir1, dir1, dir2, midpoint) == 0.);
    fail_unless(vec_cmp(midpoint, dir1));
}
END_TEST

START_TEST(test_point_position)
{
    /* Generate target information based on a known point. In the simple case,
       calculated point must equal known point and average ray distance == 0.
       Then jigg the cameras symmetrically to get the same points again but
       with an analytically derivable ray distance. */

    int cam, num_cams = 4;
    vec2d targs_plain[4], targs_jigged[4];

    Calibration *calib[4];
    char ori_tmpl[] = "cal/sym_cam%d.tif.ori";
    char ori_name[25];
    mm_np media_par = {1, 1., {1., 0., 0.}, {1., 0., 0.}, 1.};
    
    vec3d point = {17, 42, 0}; /* Something in the FOV, non-symmetric. */
    vec3d res, jigged;
    double jigg_amp = 0.5, skew_dist, jigged_correct;

    /* Target generation requires an existing calibration. */
    chdir("testing_fodder/");

    /* Four cameras on 4 quadrants. */
    for (cam = 0; cam < num_cams; cam++) {
        sprintf(ori_name, ori_tmpl, cam + 1);
        calib[cam] = read_calibration(ori_name, "cal/cam1.tif.addpar", NULL);

        img_coord(point, calib[cam], &media_par,
            &(targs_plain[cam][0]), &(targs_plain[cam][1]));

        vec_copy(jigged, point);
        jigged[1] += ((cam % 2) ? jigg_amp : -jigg_amp);
        img_coord(jigged, calib[cam], &media_par,
            &(targs_jigged[cam][0]), &(targs_jigged[cam][1]));
    }

    skew_dist = point_position(targs_plain, num_cams, &media_par, calib, res);
    fail_unless(skew_dist < 1e-10);
    vec_subt(point, res, res);
    fail_unless(vec_norm(res) < 1e-10);

    skew_dist = point_position(targs_jigged, num_cams, &media_par, calib, res);
    jigged_correct = 4*(2*jigg_amp)/6;
    /* two thirds, but because of details: each disagreeing pair (4 out of 6)
       has a 2*jigg_amp error because the cameras are moved in opposite
       directions. */
    fail_unless(fabs(skew_dist - jigged_correct) < 0.05);
    vec_subt(point, res, res);
    fail_unless(vec_norm(res) < 0.01);
    
    for (cam = 0; cam < num_cams; cam++) {
        free(calib[cam]);
    }
}
END_TEST

START_TEST(test_convergence_measure)
{
    /* Generate target information based on known points. In the simple case,
       convergence will be spot-on. Then generate other targets based on a
       per-camera jigging of 3D points and get convergence measure compatible
       with the jig amplitude. */

    vec3d known[16], jigged;
    vec2d* targets[16];
    Calibration *calib[4];

    int num_cams = 4, num_pts = 16;
    int cam, cpt_vert, cpt_horz, cpt_ix;
    double jigg_amp = 0.5, jigged_skew_dist, jigged_correct;

    char ori_tmpl[] = "cal/sym_cam%d.tif.ori";
    char ori_name[25];

    /* Using a neutral medium, this isn't what's tested. */
    mm_np media_par = {1, 1., {1., 0., 0.}, {1., 0., 0.}, 1.};
    control_par *cpar;

    /* Target generation requires an existing calibration. */
    chdir("testing_fodder/");
    cpar = read_control_par("parameters/ptv.par");

    /* Four cameras on 4 quadrants looking down into a calibration target.
       Calibration taken from an actual experimental setup */
    for (cam = 0; cam < num_cams; cam++) {
        sprintf(ori_name, ori_tmpl, cam + 1);
        calib[cam] = read_calibration(ori_name, "cal/cam1.tif.addpar", NULL);
    }

    /* Reference points before jigging: */
    for (cpt_horz = 0; cpt_horz < 4; cpt_horz++) {
        for (cpt_vert = 0; cpt_vert < 4; cpt_vert++) {
            cpt_ix = cpt_horz*4 + cpt_vert;
            vec_set(known[cpt_ix], cpt_vert * 10, cpt_horz * 10, 0);
        }
    }

    /* Plain case: */
    for (cpt_ix = 0; cpt_ix < num_pts; cpt_ix++) {
        targets[cpt_ix] = (vec2d *) calloc(num_cams, sizeof(vec2d));

        for (cam = 0; cam < num_cams; cam++) {
            img_coord(known[cpt_ix], calib[cam], &media_par,
                &(targets[cpt_ix][cam][0]),
                &(targets[cpt_ix][cam][1]));
        }
    }
    fail_unless(fabs(weighted_dumbbell_precision(
        targets, 16, num_cams, &media_par, calib, 1, 0)) < 1e-10);
    /* With dumbbell length: */
    fail_unless(fabs(weighted_dumbbell_precision(
        targets, 16, num_cams, &media_par, calib, 10, 10)) < 1e-10);

    /* Jigged case (reusing target memory), moving the points and cameras
       in parallel to create a known shift between parallel rays. */
    for (cam = 0; cam < num_cams; cam++) {
        calib[cam]->ext_par.y0 += ((cam % 2) ? jigg_amp : -jigg_amp);

        for (cpt_ix = 0; cpt_ix < num_pts; cpt_ix++) {
            vec_copy(jigged, known[cpt_ix]);
            jigged[1] += ((cam % 2) ? jigg_amp : -jigg_amp);

            img_coord(jigged, calib[cam], &media_par,
                &(targets[cpt_ix][cam][0]),
                &(targets[cpt_ix][cam][1]));
        }
    }
    jigged_skew_dist = weighted_dumbbell_precision(
        targets, 16, num_cams, &media_par, calib, 1, 0);
    jigged_correct = 16*4*(2*jigg_amp)/(16*6);
    /* two thirds, but because of details: each disagreeing pair (4 out of 6)
       has a 2*jigg_amp error because the cameras are moved in opposite
       directions. */
    fail_unless(fabs(jigged_skew_dist - jigged_correct) < 0.05 );
    
    for (cam = 0; cam < num_cams; cam++) {
        free(calib[cam]);
    }
    for (cpt_ix = 0; cpt_ix < num_pts; cpt_ix++) {
        free(targets[cpt_ix]);
    }
    free_control_par(cpar);
}
END_TEST


static void rotate_y(vec3d v, double deg) {
    double a = deg * M_PI / 180., x = v[0], z = v[2];
    v[0] = cos(a) * x + sin(a) * z;
    v[2] = -sin(a) * x + cos(a) * z;
}

/* The glass tilt directions in orient() (interfflag) must be perpendicular
   to a tilted glass normal. Glass at 20 deg about Y, start 1 deg further
   about Y: the 3DPTV basis could not represent that direction and the fit
   stopped ~0.02 deg short. */
START_TEST(test_orient_tilted_glass)
{
    Calibration *cal;
    control_par *cpar;
    orient_par *opar;
    vec3d fix[64], true_g, g;
    target pix[64];
    double sigmabeta[20], *resi, xp, yp, cos_err, err_deg;
    int i, ix, iy, iz, pt_id = 0;

    for (ix = 0; ix < 4; ix++)
        for (iy = 0; iy < 4; iy++)
            for (iz = 0; iz < 4; iz++)
                vec_set(fix[pt_id++], (ix * 10) - 60, iy * 5, iz * 5);

    fail_if((cal = read_calibration("testing_fodder/cal/sym_cam1.tif.ori",
        "testing_fodder/cal/cam1.tif.addpar", NULL)) == NULL);
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par")) == NULL);
    fail_if((opar = read_orient_par("testing_fodder/parameters/orient.par")) == NULL);

    vec_set(true_g, cal->glass_par.vec_x, cal->glass_par.vec_y, cal->glass_par.vec_z);
    rotate_y(true_g, 20.);
    cal->glass_par.vec_x = true_g[0];
    cal->glass_par.vec_y = true_g[1];
    cal->glass_par.vec_z = true_g[2];

    for (i = 0; i < 64; i++) {
        img_coord(fix[i], cal, cpar->mm, &xp, &yp);
        metric_to_pixel(&(pix[i].x), &(pix[i].y), xp, yp, cpar);
        pix[i].pnr = i;
    }

    vec_copy(g, true_g);
    rotate_y(g, 1.);
    cal->glass_par.vec_x = g[0];
    cal->glass_par.vec_y = g[1];
    cal->glass_par.vec_z = g[2];

    opar->interfflag = 1;
    fail_if((resi = orient(cal, cpar, 64, fix, pix, opar, sigmabeta)) == NULL);
    free(resi);

    vec_set(g, cal->glass_par.vec_x, cal->glass_par.vec_y, cal->glass_par.vec_z);
    cos_err = vec_dot(g, true_g) / vec_norm(g) / vec_norm(true_g);
    err_deg = acos(cos_err < 1. ? cos_err : 1.) * 180. / M_PI;
    ck_assert_msg(err_deg < 0.005, "glass direction still %f deg off\n", err_deg);

    free(cal);
    free(opar);
    free_control_par(cpar);
}
END_TEST

/* orient() fits the distortion and affine parameters. It once removed them
   from the detected points as well as adding them to the projection that
   these are compared with, so they counted twice: every step was twice too
   large, the iteration flipped back and forth and failed, and where it did
   converge the parameters were half their size. Here the camera has all of
   them, the start none, and the image points are exact. */
START_TEST(test_orient_distortion)
{
    Calibration *cal, truth;
    control_par *cpar;
    orient_par *opar;
    vec3d fix[126];
    target pix[126];
    double sigmabeta[20], *resi, xp, yp, x0, y0, err, max_err = 0;
    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
    int i, ix, iy, iz, n = 0;

    for (ix = 0; ix < 7; ix++)
        for (iy = 0; iy < 6; iy++)
            for (iz = 0; iz < 3; iz++)
                vec_set(fix[n++], -68 + 10 * ix, -20 + 8 * iy, -15 + 15 * iz);

    fail_if((cal = read_calibration("testing_fodder/cal/sym_cam1.tif.ori",
        "testing_fodder/cal/cam1.tif.addpar", NULL)) == NULL);
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par")) == NULL);
    fail_if((opar = read_orient_par("testing_fodder/parameters/orient.par")) == NULL);

    cal->added_par.k1 = 1e-5;
    cal->added_par.k2 = 1e-7;
    cal->added_par.k3 = 0;
    cal->added_par.p1 = 2e-5;
    cal->added_par.p2 = -1e-5;
    cal->added_par.scx = 1.001;
    cal->added_par.she = 5e-4;
    truth = *cal;

    for (i = 0; i < n; i++) {
        img_coord(fix[i], cal, cpar->mm, &xp, &yp);
        metric_to_pixel(&(pix[i].x), &(pix[i].y), xp, yp, cpar);
        pix[i].pnr = i;
        xmin = fmin(xmin, pix[i].x); xmax = fmax(xmax, pix[i].x);
        ymin = fmin(ymin, pix[i].y); ymax = fmax(ymax, pix[i].y);
    }
    /* The points must spread over the image to determine the distortion. */
    ck_assert_msg(xmin > 0 && xmax < cpar->imx && ymin > 0 && ymax < cpar->imy
        && xmax - xmin > 0.5 * cpar->imx && ymax - ymin > 0.5 * cpar->imy,
        "points cover x %.0f-%.0f, y %.0f-%.0f\n", xmin, xmax, ymin, ymax);

    cal->added_par.k1 = cal->added_par.k2 = 0;
    cal->added_par.p1 = cal->added_par.p2 = 0;
    cal->added_par.scx = 1;
    cal->added_par.she = 0;
    cal->ext_par.x0 += 2;
    cal->ext_par.z0 -= 3;
    cal->ext_par.phi += 0.01;

    opar->ccflag = opar->xhflag = opar->yhflag = 1;
    opar->k1flag = opar->k2flag = opar->p1flag = opar->p2flag = 1;
    opar->scxflag = opar->sheflag = 1;
    resi = orient(cal, cpar, n, fix, pix, opar, sigmabeta);
    ck_assert_msg(resi != NULL, "orient() did not converge\n");
    free(resi);

    for (i = 0; i < n; i++) {
        img_coord(fix[i], cal, cpar->mm, &xp, &yp);
        metric_to_pixel(&x0, &y0, xp, yp, cpar);
        err = hypot(x0 - pix[i].x, y0 - pix[i].y);
        if (err > max_err) max_err = err;
    }
    ck_assert_msg(max_err < 1e-3, "projection off by up to %g pixel\n", max_err);

    ck_assert_msg(fabs(cal->added_par.k1 / truth.added_par.k1 - 1) < 0.01,
        "k1 = %g, not %g\n", cal->added_par.k1, truth.added_par.k1);
    ck_assert_msg(fabs(cal->added_par.k2 / truth.added_par.k2 - 1) < 0.01,
        "k2 = %g, not %g\n", cal->added_par.k2, truth.added_par.k2);
    ck_assert_msg(fabs(cal->added_par.p1 / truth.added_par.p1 - 1) < 0.01,
        "p1 = %g, not %g\n", cal->added_par.p1, truth.added_par.p1);
    ck_assert_msg(fabs(cal->added_par.p2 / truth.added_par.p2 - 1) < 0.01,
        "p2 = %g, not %g\n", cal->added_par.p2, truth.added_par.p2);
    ck_assert_msg(fabs((cal->added_par.scx - 1) / (truth.added_par.scx - 1) - 1)
        < 0.01, "scx = %.7f, not %.7f\n", cal->added_par.scx,
        truth.added_par.scx);
    ck_assert_msg(fabs(cal->added_par.she / truth.added_par.she - 1) < 0.01,
        "she = %g, not %g\n", cal->added_par.she, truth.added_par.she);
    ck_assert_msg(fabs(cal->int_par.cc - truth.int_par.cc) < 1e-3
        && fabs(cal->ext_par.x0 - truth.ext_par.x0) < 1e-3
        && fabs(cal->ext_par.z0 - truth.ext_par.z0) < 1e-3
        && fabs(cal->ext_par.phi - truth.ext_par.phi) < 1e-6,
        "cc %f x0 %f z0 %f phi %f\n", cal->int_par.cc, cal->ext_par.x0,
        cal->ext_par.z0, cal->ext_par.phi);

    free(cal);
    free(opar);
    free_control_par(cpar);
}
END_TEST

/* Started at the true camera, a fit of k1 alone must stay there. With the
   distortion counted twice it moved k1 to about half. */
START_TEST(test_orient_distortion_stays)
{
    Calibration *cal;
    control_par *cpar;
    orient_par *opar;
    vec3d fix[126];
    target pix[126];
    double sigmabeta[20], *resi, xp, yp;
    int i, ix, iy, iz, n = 0;

    for (ix = 0; ix < 7; ix++)
        for (iy = 0; iy < 6; iy++)
            for (iz = 0; iz < 3; iz++)
                vec_set(fix[n++], -68 + 10 * ix, -20 + 8 * iy, -15 + 15 * iz);

    fail_if((cal = read_calibration("testing_fodder/cal/sym_cam1.tif.ori",
        "testing_fodder/cal/cam1.tif.addpar", NULL)) == NULL);
    fail_if((cpar = read_control_par("testing_fodder/parameters/ptv.par")) == NULL);
    fail_if((opar = read_orient_par("testing_fodder/parameters/orient.par")) == NULL);
    cal->added_par.k1 = 1e-5;

    for (i = 0; i < n; i++) {
        img_coord(fix[i], cal, cpar->mm, &xp, &yp);
        metric_to_pixel(&(pix[i].x), &(pix[i].y), xp, yp, cpar);
        pix[i].pnr = i;
    }

    opar->k1flag = 1;
    resi = orient(cal, cpar, n, fix, pix, opar, sigmabeta);
    ck_assert_msg(resi != NULL, "orient() did not converge\n");
    free(resi);
    ck_assert_msg(fabs(cal->added_par.k1 / 1e-5 - 1) < 1e-4,
        "k1 moved from 1e-05 to %g\n", cal->added_par.k1);

    free(cal);
    free(opar);
    free_control_par(cpar);
}
END_TEST


Suite* orientation_suite(void) {
    Suite *s = suite_create ("Orientation");

    TCase *tc = tcase_create ("File Reading");
    tcase_add_test(tc, test_file_reading);
    tcase_add_test(tc, test_calblock_content);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Raw orientation");
    tcase_add_test(tc, test_raw_orient);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Orientation");
    tcase_add_test(tc, test_orient);
    tcase_add_test(tc, test_orient_tilted_glass);
    tcase_add_test(tc, test_orient_distortion);
    tcase_add_test(tc, test_orient_distortion_stays);
    suite_add_tcase (s, tc);

    return s;
}

int main(void) {
    int number_failed;
    Suite *s = orientation_suite();
    SRunner *sr = srunner_create (s);
    srunner_run_all (sr, CK_ENV);
    number_failed = srunner_ntests_failed (sr);
    srunner_free (sr);
    return (number_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
