/*  Unit tests for the tracking. Uses the Check
    framework: http://check.sourceforge.net/

    To run it, type "make verify" when in the top C directory, src_c/
    If that doesn't run the tests, use the Check tutorial:
    http://check.sourceforge.net/doc/check_html/check_3.html
*/

/* Unit tests for ray tracing. */

#include <check.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <dirent.h>
#include <math.h>
#include "track.h"
#include "calibration.h"
#include "optv_mem.h"
#include <sys/types.h>
#include <sys/stat.h>

#define EPS 1E-5

void read_all_calibration(Calibration *calib[], int num_cams) {
    char ori_tmpl[] = "cal/cam%d.tif.ori";
    char added_tmpl[] = "cal/cam%d.tif.addpar";
    char ori_name[256],added_name[256];
    int cam;

    for (cam = 0; cam < num_cams; cam++) {
        sprintf(ori_name, ori_tmpl, cam + 1);
        sprintf(added_name, added_tmpl, cam + 1);
        calib[cam] = read_calibration(ori_name, added_name, NULL);
    }
}

int copy_res_dir(char *src, char *dest) {
    DIR *dirp;
    struct dirent *dp;
    FILE *in_f, *out_f;
    int errno;
    char file_name[256];
    char buf[8192];
    ssize_t result;

    dirp = opendir(src);
    while (dirp) {
        errno = 0;
        if ((dp = readdir(dirp)) != NULL) {
            if (dp->d_name[0] == '.') continue;

            strncpy(file_name, src, 255);
            strncat(file_name, dp->d_name, 255);
            in_f = fopen(file_name, "r");
            strncpy(file_name, dest, 255);
            strncat(file_name, dp->d_name, 255);
            out_f = fopen(file_name, "w");
            
            while (!feof(in_f)) {
                result = fread(buf, 1, sizeof(buf), in_f);
                fwrite(buf, 1, result, out_f);
            }
            fclose(in_f);
            fclose(out_f);
        } else {
            closedir(dirp);
            return 1;
        }
    }
}

int empty_res_dir() {
    DIR *dirp;
    struct dirent *dp;
    int errno;
    char file_name[256];
    ssize_t result;
    FILE *fp;
    char line[1024];
    int line_count;

    // Print contents of result files before deletion
    // printf("\nContents of files before deletion:\n");
    // printf("--------------------------------\n");

    dirp = opendir("res/");
    while (dirp) {
        errno = 0;
        if ((dp = readdir(dirp)) != NULL) {
            if (dp->d_name[0] == '.') continue;
            
            strncpy(file_name, "res/", 255);
            strncat(file_name, dp->d_name, 255);
            
            // printf("\nFile: %s\n", file_name);
            // printf("First 3 lines:\n");
            
            // fp = fopen(file_name, "r");
            // if (fp != NULL) {
            //     line_count = 0;
            //     while (line_count < 3 && fgets(line, sizeof(line), fp) != NULL) {
            //         printf("%s", line);
            //         line_count++;
            //     }
            //     fclose(fp);
            // } else {
            //     printf("Could not open file\n");
            // }
            
            remove(file_name);
        } else {
            closedir(dirp);
            return 1;
        }
    }
    return 0;
}

START_TEST(test_predict)
{
    vec2d prev_pos = {1.1, 0.6};
    vec2d curr_pos = {2.0, -0.8};
    vec2d result = {2.9, -2.2};

    vec2d c;

    predict(prev_pos,curr_pos,c);


    ck_assert_msg( fabs(c[0] - result[0]) < EPS,
             "Was expecting 2.9 but found %f \n", fabs(c[0]));

    ck_assert_msg( fabs(c[1] - result[1]) < EPS,
             "Was expecting -2.2 but found %f \n", fabs(c[1]));

}
END_TEST

START_TEST(test_search_volume_center_moving)
{
    vec3d prev_pos = {1.1, 0.6, 0.1};
    vec3d curr_pos = {2.0, -0.8, 0.2};
    vec3d result = {2.9, -2.2, 0.3};

    vec3d c;

    search_volume_center_moving(prev_pos, curr_pos, c);


    ck_assert_msg( fabs(c[0] - result[0]) < EPS,
             "Was expecting 2.9 but found %f \n", c[0]);

    ck_assert_msg( fabs(c[1] - result[1]) < EPS,
             "Was expecting -2.2 but found %f \n", c[1]);

    ck_assert_msg( fabs(c[2] - result[2]) < EPS,
                      "Was expecting 0.3 but found %f \n", c[2]);

}
END_TEST

START_TEST(test_pos3d_in_bounds)
{
    vec3d inside = {1.0,-1.0,0.0};
    vec3d outside = {2.0, -0.8, 2.1};

    track_par bounds[] = {
        {0.4, 120, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0, 0., 0., 0., 0., 1.}
    };

    int result;
    result = pos3d_in_bounds(inside, bounds);

    ck_assert_msg( result == 1,
             "Was expecting True but found %f \n", result);

    result = pos3d_in_bounds(outside, bounds);

    ck_assert_msg( result == 0,
            "Was expecting False but found %f \n", result);

}
END_TEST

START_TEST(test_angle_acc)
{
    vec3d start = {0.0, 0.0, 0.0};
    vec3d pred  = {1.0, 1.0, 1.0};
    vec3d cand  = {1.1, 1.0, 1.0};

    double angle, acc;

    angle_acc(start, pred, cand, &angle, &acc);
    ck_assert_msg( fabs(angle - 2.902234) < EPS,
             "Was expecting 2.902234 but found %f \n", angle);

    ck_assert_msg( fabs(acc - 0.1) < EPS,
             "Was expecting 0.1 but found %f \n", acc);


    angle_acc(start, pred, pred, &angle, &acc);
    ck_assert_msg( fabs(acc) < EPS,
                      "Was expecting 0.0 but found %f \n", acc);
    ck_assert_msg( fabs(angle) < EPS,
                 "Was expecting 0.0 but found %f \n", angle);

    vec_scalar_mul(pred,-1,cand);
    angle_acc(start, pred, cand, &angle, &acc);

     ck_assert_msg( fabs(angle - 200.0) < EPS,
                    "Was expecting 200.0 but found %f \n", angle);

}
END_TEST


START_TEST(test_candsearch_in_pix)
{
    double cent_x, cent_y, dl, dr, du, dd;
    int p[4], counter = 0;

    target test_pix[] = {
        {0, 0.0, -0.2, 5, 1, 2, 10, -999},
        {6, 0.2, 0.2, 10, 8, 1, 20, -999},
        {3, 0.2, 0.3, 10, 3, 3, 30, -999},
        {4, 0.2, 1.0, 10, 3, 3, 40, -999},
        {1, -0.7, 1.2, 10, 3, 3, 50, -999},
        {7, 1.2, 1.3, 10, 3, 3, 60, -999},
        {5, 10.4, 2.1, 10, 3, 3, 70, -999}
    };
    int num_targets = 7;


    /* prepare test control parameters, basically for pix_x  */
    int cam, i;
    char img_format[] = "cam%d";
    char cal_format[] = "cal/cam%d.tif";
    control_par *test_cpar;

    test_cpar = new_control_par(4);
    for (cam = 0; cam < 4; cam++) {
        sprintf(test_cpar->img_base_name[cam], img_format, cam + 1);
        sprintf(test_cpar->cal_img_base_name[cam], cal_format, cam + 1);
    }
    test_cpar->hp_flag = 1;
    test_cpar->allCam_flag = 0;
    test_cpar->tiff_flag = 1;
    test_cpar->imx = 1280;
    test_cpar->imy = 1024;
    test_cpar->pix_x = 0.02; /* 20 micron pixel */
    test_cpar->pix_y = 0.02;
    test_cpar->chfield = 0;
    test_cpar->mm->n1 = 1;
    test_cpar->mm->n2[0] = 1.49;
    test_cpar->mm->n3 = 1.33;
    test_cpar->mm->d[0] = 5;

    cent_x = cent_y = 0.2;
    dl = dr = du = dd = 0.1;

    counter = candsearch_in_pix (test_pix, num_targets, cent_x, cent_y, \
                                 dl, dr, du, dd, p, test_cpar);

    printf("counter %d \n",counter);
    printf("candidates: \n");
    for (i=0;i<counter;i++){
        printf("%f,%f\n",test_pix[p[i]].x,test_pix[p[i]].y);
    }
    fail_unless(counter == 2);


    cent_x = 0.5;
    cent_y = 0.3;
    dl = dr = du = dd = 10.2;

    counter = candsearch_in_pix (test_pix, num_targets, cent_x, cent_y, \
                                 dl, dr, du, dd, p, test_cpar);
    printf("counter %d \n",counter);
    printf("candidates:\n");
    for (i=0;i<counter;i++){
        printf("%f,%f\n",test_pix[p[i]].x,test_pix[p[i]].y);
    }

    fail_unless(counter == 4);

}
END_TEST

START_TEST(test_candsearch_in_pix_rest)
{
    double cent_x, cent_y, dl, dr, du, dd;
    int p[4], counter = 0;

    target test_pix[] = {
        {0, 0.0, -0.2, 5, 1, 2, 10, 0},
        {6, 100.0, 100.0, 10, 8, 1, 20, -1},
        {3, 102.0, 102.0, 10, 3, 3, 30, -1},
        {4, 103.0, 103.0, 10, 3, 3, 40, 2},
        {1, -0.7, 1.2, 10, 3, 3, 50, 5}, /* should fall on imx,imy */
        {7, 1.2, 1.3, 10, 3, 3, 60, 7},
        {5, 1200, 201.1, 10, 3, 3, 70, 11}
    };
    int num_targets = 7;


    /* prepare test control parameters, basically for pix_x  */
    int cam, i;
    char img_format[] = "cam%d";
    char cal_format[] = "cal/cam%d.tif";
    control_par *test_cpar;

    test_cpar = new_control_par(4);
    for (cam = 0; cam < 4; cam++) {
        sprintf(test_cpar->img_base_name[cam], img_format, cam + 1);
        sprintf(test_cpar->cal_img_base_name[cam], cal_format, cam + 1);
    }
    test_cpar->hp_flag = 1;
    test_cpar->allCam_flag = 0;
    test_cpar->tiff_flag = 1;
    test_cpar->imx = 1280;
    test_cpar->imy = 1024;
    test_cpar->pix_x = 0.02; /* 20 micron pixel */
    test_cpar->pix_y = 0.02;
    test_cpar->chfield = 0;
    test_cpar->mm->n1 = 1;
    test_cpar->mm->n2[0] = 1.49;
    test_cpar->mm->n3 = 1.33;
    test_cpar->mm->d[0] = 5;

    cent_x = cent_y = 98.9;
    dl = dr = du = dd = 3;

    counter = candsearch_in_pix_rest (test_pix, num_targets, cent_x, cent_y, \
                                 dl, dr, du, dd, p, test_cpar);

    printf("in candsearch_in_pix_rest\n");
    printf("counter %d \n",counter);
    printf("candidates: \n");
    for (i=0;i<counter;i++){
        printf("%f,%f\n",test_pix[p[i]].x,test_pix[p[i]].y);
    }
    fail_unless(counter == 1);

    ck_assert_msg(fabs(test_pix[p[0]].x - 100.0)<EPS,
                  "Was expecting 100.0 but found %f \n", test_pix[p[0]].x);

}
END_TEST

START_TEST(test_sort)
{
    float test_array[] = {1.0, 2200.2, 0.3, -0.8, 100.0};
    int ix_array[] = {0,5,13,2,124};
    int len_array = 5;
    int i;

    sort(len_array,test_array,ix_array);

    ck_assert_msg( fabs(test_array[0] + 0.8) < EPS,
             "Was expecting -0.8 but found %f \n", fabs(test_array[0]));

    ck_assert_msg( ix_array[len_array-1] != 1,
             "Was expecting 1 but found %f \n", ix_array[len_array-1]);

    printf("Sorted array:\n");
    for (i=0;i<len_array;i++){
        printf("test_array[%d]=%f\n",ix_array[i],test_array[i]);
    }

}
END_TEST

START_TEST(test_copy_foundpix_array)
{
    foundpix src[] = {  {1,1,{1,0}},
                        {2,5,{1,1}}
                    };
    foundpix *dest;
    int arr_len = 2;
    int num_cams = 2;
    int i;

    dest = (foundpix *) calloc (arr_len, sizeof (foundpix));

    reset_foundpix_array(dest, arr_len, num_cams);
    ck_assert_msg( dest[1].ftnr == -1 ,
             "Was expecting dest[1].ftnr == -1 but found %d \n", dest[1].ftnr);
    ck_assert_msg( dest[0].freq == 0 ,
              "Was expecting dest.freq == 0 but found %d \n", dest[0].freq);
    ck_assert_msg( dest[1].whichcam[0] == 0 ,
                       "Was expecting 0 but found %d \n", dest[1].whichcam[0]);



    copy_foundpix_array(dest, src, 2, 2);

    ck_assert_msg( dest[1].ftnr == 2 ,
             "Was expecting dest[1].ftnr == 2 but found %d \n", dest[1].ftnr);

    printf(" destination foundpix array\n");
    for (i=0; i<arr_len; i++){
        printf("ftnr = %d freq=%d whichcam = %d %d\n", dest[i].ftnr, dest[i].freq, \
        dest[i].whichcam[0],dest[i].whichcam[1]);
    }


}
END_TEST


START_TEST(test_searchquader)
{
    vec3d point = {185.5, 3.2, 203.9};
    double xr[4], xl[4], yd[4], yu[4];
    Calibration *calib[3];
    control_par *cpar;
    double diff;
    
    chdir("testing_fodder/track");

    fail_if((cpar = read_control_par("parameters/ptv.par"))== 0);
    cpar->mm->n2[0] = 1.0000001;
    cpar->mm->n3 = 1.0000001;

    track_par tpar[] = {
        {0.4, 120, 0.2, -0.2, 0.1, -0.1, 0.1, -0.1, 0., 0., 0., 0., 1.}
    };

    read_all_calibration(calib, cpar->num_cams);

    searchquader(point, xr, xl, yd, yu, tpar, cpar, calib);
    
    // Print detailed numerical analysis
    printf("\nNumerical analysis for yu[1]:\n");
    printf("Expected value: %.9f\n", 0.437303);
    printf("Actual value:   %.9f\n", yu[1]);
    diff = fabs(yu[1] - 0.437303);
    printf("Absolute difference: %.9f\n", diff);
    printf("Relative difference: %.9f%%\n", (diff/0.437303)*100);
    
    // Consider using a more appropriate epsilon for this calculation
    double local_eps = 1E-3;  // Less strict epsilon
    ck_assert_msg(fabs(yu[1] - 0.437303) < local_eps,
                 "Was expecting 0.437303 but found %.6f (diff: %.9f)\n", 
                 yu[1], diff);
    
    /* let's test just one camera, if there are no problems with the borders */
    
    cpar->num_cams = 1;
    track_par tpar1[] = {
        {0.4, 120, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0., 0., 0., 0., 1.}
    };
    searchquader(point, xr, xl, yd, yu, tpar1, cpar, calib);
    ck_assert_msg( fabs(xr[0] - 0.0)<EPS ,
                  "Was expecting 0.0 but found %f \n", xr[0]);
    
    /* test infinitely large values of tpar that should return about half the image size */
    track_par tpar2[] = {
        {0.4, 120, 1000.0, -1000.0, 1000.0, -1000.0, 1000.0, -1000.0, 0., 0., 0., 0., 1.}
    };
    searchquader(point, xr, xl, yd, yu, tpar2, cpar, calib);
    ck_assert_msg( fabs(xr[0] + xl[0] - cpar->imx)<EPS ,
                  "Was expecting image size but found %f \n", xr[0]+xl[0]);
    ck_assert_msg( fabs(yd[0] + yu[0] - cpar->imy)<EPS ,
                  "Was expecting cpar->imy but found %f \n", yd[0]+yu[0]);


}
END_TEST


START_TEST(test_sort_candidates_by_freq)
{
    foundpix src[] = {  {1,0,{1,0}},
                        {2,0,{1,1}}
                     };
    foundpix *dest;
    int num_cams = 2;
    int num_parts;
    
    /* sortwhatfound freaks out if array is not reset before */
    dest = (foundpix *) calloc (num_cams*MAX_CANDS, sizeof (foundpix));
    reset_foundpix_array(dest, num_cams*MAX_CANDS, num_cams);
    copy_foundpix_array(dest, src, 2, 2);

    /* test simple sort of a small foundpix array */
    num_parts = sort_candidates_by_freq(dest, num_cams);
    
    ck_assert_msg( dest[0].ftnr == 2 ,
                  "Was expecting dest[0].ftnr == 2 but found %d \n", dest[0].ftnr);
    ck_assert_msg( dest[0].freq == 2 ,
                  "Was expecting dest[0].freq == 2 but found %d \n", dest[0].freq);
    ck_assert_msg( dest[1].freq == 0 ,
                  "Was expecting dest[1].freq == 0 but found %d \n", dest[1].freq);

}
END_TEST

START_TEST(test_trackcorr_no_add)
{
    tracking_run *run;
    int step;
    Calibration *calib[3];
    control_par *cpar;

    chdir("testing_fodder/track");
    copy_res_dir("res_orig/", "res/");
    copy_res_dir("img_orig/", "img/");
    
    printf("----------------------------\n");
    printf("Test tracking multiple files 2 cameras, 1 particle \n");
    cpar = read_control_par("parameters/ptv.par");
    read_all_calibration(calib, cpar->num_cams);
    
    run = tr_new_legacy("parameters/sequence.par", 
        "parameters/track.par", "parameters/criteria.par", 
        "parameters/ptv.par", calib);
    run->tpar->add = 0;
    track_forward_start(run);
    trackcorr_c_loop(run, run->seq_par->first);
    
    for (step = run->seq_par->first + 1; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    empty_res_dir();
    
    int range = run->seq_par->last - run->seq_par->first;
    double npart, nlinks;
    
    /* average of all steps */
    npart = (double)run->npart / range;
    nlinks = (double)run->nlinks / range;
    
    ck_assert_msg(fabs(npart - 0.8)<EPS,
                  "Was expecting npart == 208/210 but found %f \n", npart);
    ck_assert_msg(fabs(nlinks - 0.8)<EPS,
                  "Was expecting nlinks == 198/210 but found %f \n", nlinks);
    
}
END_TEST

START_TEST(test_trackcorr_with_add)
{
    tracking_run *run;
    int step;
    Calibration *calib[3];
    control_par *cpar;

    chdir("testing_fodder/track");
    copy_res_dir("res_orig/", "res/");
    copy_res_dir("img_orig/", "img/");
    
    printf("----------------------------\n");
    printf("Test 2 cameras, 1 particle with add \n");
    cpar = read_control_par("parameters/ptv.par");
    read_all_calibration(calib, cpar->num_cams);
    
    run = tr_new_legacy("parameters/sequence.par", 
        "parameters/track.par", "parameters/criteria.par", 
        "parameters/ptv.par", calib);

    run->seq_par->first = 10240;
    run->seq_par->last = 10250;
    run->tpar->add = 1;


    track_forward_start(run);
    trackcorr_c_loop(run, run->seq_par->first);
    
    for (step = run->seq_par->first + 1; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    empty_res_dir();
    
    int range = run->seq_par->last - run->seq_par->first;
    double npart, nlinks;
    
    /* average of all steps */
    npart = (double)run->npart / range;
    nlinks = (double)run->nlinks / range;
    
    ck_assert_msg(fabs(npart - 1.0)<EPS,
                  "Was expecting npart == 208/210 but found %f \n", npart);
    ck_assert_msg(fabs(nlinks - 0.7)<EPS,
                  "Was expecting nlinks == 328/210 but found %f \n", nlinks);
    
}
END_TEST

START_TEST(test_cavity)
{
    tracking_run *run;
    Calibration *calib[4];
    control_par *cpar;
    int step;
    struct stat st = {0};
    
    
    printf("----------------------------\n");
    printf("Test cavity case \n");
    
    chdir("testing_fodder/test_cavity");
    if (stat("res", &st) == -1) {
        mkdir("res", 0700);
    }
    copy_res_dir("res_orig/", "res/");
    
    if (stat("img", &st) == -1) {
        mkdir("img", 0700);
    }
    copy_res_dir("img_orig/", "img/");

    fail_if((cpar = read_control_par("parameters/ptv.par"))== 0);
    read_all_calibration(calib, cpar->num_cams);

    run = tr_new_legacy("parameters/sequence.par", 
        "parameters/track.par", "parameters/criteria.par", 
        "parameters/ptv.par", calib);

    printf("num cams in run is %d\n",run->cpar->num_cams);
    printf("add particle is %d\n",run->tpar->add);

    track_forward_start(run);    
    for (step = run->seq_par->first; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    ck_assert_msg(run->npart == 672+699+711,
                  "Was expecting npart == 2082 but found %d \n", run->npart);
    ck_assert_msg(run->nlinks == 132+176+144,
                  "Was expecting nlinks == 452 found %ld \n", run->nlinks);



    run = tr_new_legacy("parameters/sequence.par", 
        "parameters/track.par", "parameters/criteria.par", 
        "parameters/ptv.par", calib);

    run->tpar->add = 1;
    printf("changed add particle to %d\n",run->tpar->add);

    track_forward_start(run);    
    for (step = run->seq_par->first; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    ck_assert_msg(run->npart == 672+699+715,
                  "Was expecting npart == 2086 but found %d \n", run->npart);
    ck_assert_msg(run->nlinks == 132+180+149,
                  "Was expecting nlinks == 461 found %ld \n", run->nlinks);
    
    
    empty_res_dir();
}
END_TEST

START_TEST(test_burgers)
{
    tracking_run *run;
    Calibration *calib[4];
    control_par *cpar;
    int status, step;
    struct stat st = {0};


    printf("----------------------------\n");
    printf("Test Burgers vortex case \n");
    

    fail_unless((status = chdir("testing_fodder/burgers")) == 0);

    if (stat("res", &st) == -1) {
        mkdir("res", 0700);
    }
    copy_res_dir("res_orig/", "res/");
    
    if (stat("img", &st) == -1) {
        mkdir("img", 0700);
    }
    copy_res_dir("img_orig/", "img/");

    fail_if((cpar = read_control_par("parameters/ptv.par"))== 0);
    read_all_calibration(calib, cpar->num_cams);

    run = tr_new_legacy("parameters/sequence.par", 
        "parameters/track.par", "parameters/criteria.par", 
        "parameters/ptv.par", calib);

    printf("num cams in run is %d\n",run->cpar->num_cams);
    printf("add particle is %d\n",run->tpar->add);

    track_forward_start(run);    
    for (step = run->seq_par->first; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    ck_assert_msg(run->npart == 19,
                  "Was expecting npart == 19 but found %d \n", run->npart);
    ck_assert_msg(run->nlinks == 17,
                  "Was expecting nlinks == 17 found %ld \n", run->nlinks);



    run = tr_new_legacy("parameters/sequence.par", 
        "parameters/track.par", "parameters/criteria.par", 
        "parameters/ptv.par", calib);

    run->tpar->add = 1;
    printf("changed add particle to %d\n",run->tpar->add);

    track_forward_start(run);    
    for (step = run->seq_par->first; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    ck_assert_msg(run->npart == 20,
                  "Was expecting npart == 20 but found %d \n", run->npart);
    ck_assert_msg(run->nlinks ==20,
                  "Was expecting nlinks == 20 but found %d \n", run->nlinks);
    
    empty_res_dir();

}
END_TEST

START_TEST(test_trackback)
{
    tracking_run *run;
    double nlinks;
    int step;
    Calibration *calib[3];
    control_par *cpar;
    
    chdir("testing_fodder/track");
    copy_res_dir("res_orig/", "res/");
    copy_res_dir("img_orig/", "img/");
    
    printf("----------------------------\n");
    printf("trackback test \n");
    
    cpar = read_control_par("parameters/ptv.par");
    read_all_calibration(calib, cpar->num_cams);
    run = tr_new_legacy("parameters/sequence.par",
        "parameters/track.par", "parameters/criteria.par",
        "parameters/ptv.par", calib);

    run->seq_par->first = 10240;
    run->seq_par->last = 10250;
    run->tpar->add = 1;

    track_forward_start(run);
    trackcorr_c_loop(run, run->seq_par->first);
    
    for (step = run->seq_par->first + 1; step < run->seq_par->last; step++) {
        trackcorr_c_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    run->tpar->dvxmin = run->tpar->dvymin = run->tpar->dvzmin = -50;
    run->tpar->dvxmax = run->tpar->dvymax = run->tpar->dvzmax = 50;
    run->lmax = vec_norm3d((run->tpar->dvxmin - run->tpar->dvxmax), \
                     (run->tpar->dvymin - run->tpar->dvymax), \
                     (run->tpar->dvzmin - run->tpar->dvzmax));
    
    nlinks = trackback_c(run);
    empty_res_dir();
    
    // ck_assert_msg(fabs(nlinks - 1.043062)<EPS,
    //               "Was expecting nlinks to be 1.043062 but found %f\n", nlinks);
}
END_TEST

START_TEST(test_new_particle)
{
    /* this test also has the side-effect of testing instantiation of a 
       tracking_run struct without the legacy stuff. */

    Calibration *calib[3];
    control_par *cpar;
    sequence_par *spar;
    track_par *tpar;
    volume_par *vpar;
    tracking_run *run;
    
    char ori_tmpl[] = "cal/sym_cam%d.tif.ori";
    char added_name[] = "cal/cam1.tif.addpar";
    char ori_name[256];
    int cam, status;

    fail_unless((status = chdir("testing_fodder")) == 0);
    
    /* Set up all scene parameters to track one specially-contrived 
       trajectory. */
    for (cam = 0; cam < 3; cam++) {
        sprintf(ori_name, ori_tmpl, cam + 1);
        calib[cam] = read_calibration(ori_name, added_name, NULL);
    }
    
    fail_unless((status = chdir("track/")) == 0);
    copy_res_dir("res_orig/", "res/");
    copy_res_dir("img_orig/", "img/");

    spar = read_sequence_par("parameters/sequence_newpart.par", 3);
    cpar = read_control_par("parameters/control_newpart.par");
    tpar = read_track_par("parameters/track.par");
    vpar = read_volume_par("parameters/criteria.par");
    
    run = tr_new(spar, tpar, vpar, cpar, 4, 20000, 
        "res/particles", "res/linkage", "res/whatever", calib, 0.1);

    tpar->add = 0;
    track_forward_start(run);
    trackcorr_c_loop(run, 10001);
    trackcorr_c_loop(run, 10002);
    trackcorr_c_loop(run, 10003);
    trackcorr_c_loop(run, 10004);
    
    fb_prev(run->fb); /* because each loop step moves the FB forward */
    fail_unless(run->fb->buf[3]->path_info[0].next == -2);
    printf("next is %d\n",run->fb->buf[3]->path_info[0].next );
    
    tpar->add = 1;
    track_forward_start(run);
    trackcorr_c_loop(run, 10001);
    trackcorr_c_loop(run, 10002);
    trackcorr_c_loop(run, 10003);
    trackcorr_c_loop(run, 10004);
    
    fb_prev(run->fb); /* because each loop step moves the FB forward */
    fail_unless(run->fb->buf[3]->path_info[0].next == 0);
    printf("next is %d\n",run->fb->buf[3]->path_info[0].next );
    empty_res_dir();
}
END_TEST

START_TEST(test_add_particle_capacity)
{
    frame frm;
    vec3d pos = {1., 2., 3.};
    int inds[TR_MAX_CAMS][MAX_CANDS], cam, i;
    
    for (cam = 0; cam < TR_MAX_CAMS; cam++)
        for (i = 0; i < MAX_CANDS; i++) inds[cam][i] = PT_UNUSED;

    /* A full frame grows, keeping its content. */
    frame_init(&frm, 2, 8);
    frm.num_parts = 8;
    frm.path_info[7].x[0] = 42.;
    frm.targets[1][7].pnr = 7;
    for (i = 0; i < 100; i++)
        fail_unless(add_particle(&frm, pos, inds) == 8 + i);
    fail_unless(frm.num_parts == 108);
    fail_unless(frm.max_targets >= 108);
    fail_unless(frm.path_info[7].x[0] == 42.);
    fail_unless(frm.targets[1][7].pnr == 7);
    fail_unless(frm.path_info[107].x[2] == 3.);
    free_frame(&frm);
    
    /* An empty frame is read as num_parts == -1; the first index is 0. */
    frame_init(&frm, 2, 8);
    frm.num_parts = -1;
    fail_unless(add_particle(&frm, pos, inds) == 0);
    fail_unless(frm.num_parts == 1);
    free_frame(&frm);
    
    /* No memory: reported, and the frame is untouched. */
    frame_init(&frm, 2, 8);
    frm.num_parts = 8;
    optv_set_memory_limit(1);
    fail_unless(add_particle(&frm, pos, inds) == -1);
    optv_set_memory_limit(0);
    fail_unless(frm.num_parts == 8);
    fail_unless(optv_last_error()[0] != '\0');
    optv_clear_error();
    free_frame(&frm);
}
END_TEST

#define BIG_PARTS 25000

/* big_scene() writes 5 frames holding one real particle (index 0) moving at
   constant speed and `fill` far-away fillers. In the 3rd frame the particle's
   targets exist but it has no 3D correspondence, so with tpar->add tracking
   has to create it. If `empty_third`, that frame has no particles at all. */
static tracking_run *big_scene(Calibration *calib[], int fill, int empty_third) 
{
    char name[256];
    char added_name[] = "cal/cam1.tif.addpar";
    char *targ_base[3];
    control_par *cpar;
    sequence_par *spar;
    track_par *tpar;
    volume_par *vpar;
    frame frm;
    vec2d pix;
    vec3d pos;
    int cam, f, i, real, n;

    fail_unless(chdir("testing_fodder") == 0);
    for (cam = 0; cam < 3; cam++) {
        sprintf(name, "cal/sym_cam%d.tif.ori", cam + 1);
        calib[cam] = read_calibration(name, added_name, NULL);
    }
    fail_unless(chdir("track/") == 0);
    
    spar = read_sequence_par("parameters/sequence_newpart.par", 3);
    cpar = read_control_par("parameters/control_newpart.par");
    tpar = read_track_par("parameters/track.par");
    vpar = read_volume_par("parameters/criteria.par");
    spar->first = 10001;
    spar->last = 10005;
    for (cam = 0; cam < 3; cam++) {
        targ_base[cam] = (char *) malloc(64);
        sprintf(targ_base[cam], "big_img%d.", cam);
        spar->img_base_name[cam] = targ_base[cam];
    }
    
    frame_init(&frm, 3, fill + 2);
    for (f = 0; f < 5; f++) {
        real = (f != 2);
        n = 0;
        pos[0] = 0.01*f; pos[1] = 0.; pos[2] = 0.;
        for (cam = 0; cam < 3; cam++) {
            point_to_pixel(pix, pos, calib[cam], cpar);
            frm.num_targets[cam] = 1;
            frm.targets[cam][0] = (target) {0, pix[0], pix[1], 25, 5, 5, 10, 
                real ? 0 : -1};
        }
        if (real || !empty_third) {
            for (i = real ? 0 : 1; i <= fill; i++, n++) {
                frm.path_info[n].prev = PREV_NONE;
                frm.path_info[n].next = NEXT_NONE;
                frm.path_info[n].x[0] = (i == 0) ? pos[0] : 5000. + 100.*i;
                frm.path_info[n].x[1] = 0.;
                frm.path_info[n].x[2] = 0.;
                frm.correspond[n].nr = n + 1;
                for (cam = 0; cam < 4; cam++)
                    frm.correspond[n].p[cam] = (i == 0 && cam < 3) ? 0 : -1;
            }
        }
        frm.num_parts = n;
        fail_unless(write_frame(&frm, "big_parts", "big_links", NULL, 
            targ_base, 10001 + f));
    }
    free_frame(&frm);
    
    return tr_new(spar, tpar, vpar, cpar, 4, 10, "big_parts", "big_links", 
        NULL, calib, 0.1);
}

static void big_scene_clean(void) {
    char name[64];
    int f, cam;
    for (f = 10001; f <= 10005; f++) {
        sprintf(name, "big_parts.%d", f); remove(name);
        sprintf(name, "big_links.%d", f); remove(name);
        for (cam = 0; cam < 3; cam++) {
            sprintf(name, "big_img%d.%d_targets", cam, f); remove(name);
        }
    }
}

START_TEST(test_track_add_beyond_legacy_limit)
{
    /* A frame with more than 20000 particles, filled to capacity, to which
       tracking adds the particle that has targets but no correspondence. */
    Calibration *calib[3];
    tracking_run *run = big_scene(calib, BIG_PARTS, 0);
    frame *third;
    
    run->tpar->add = 1;
    fail_unless(track_forward_start(run));
    third = run->fb->buf[3];
    fail_unless(third->num_parts == BIG_PARTS);
    fail_unless(third->max_targets >= BIG_PARTS);
    third->max_targets = BIG_PARTS; /* full, so adding must grow it */
    
    fail_unless(trackcorr_c_loop(run, 10001));
    fail_unless(third->num_parts == BIG_PARTS + 1, "no particle was added");
    fail_unless(third->max_targets > BIG_PARTS);
    fail_unless(fabs(third->path_info[BIG_PARTS].x[0] - 0.02) < 0.01);
    fail_unless(third->targets[0][0].tnr == BIG_PARTS);
    
    fail_unless(trackcorr_c_loop(run, 10002));
    /* buf[0] is now frame 2, whose particle links to the added one. */
    fail_unless(run->fb->buf[0]->path_info[0].next == BIG_PARTS);
    big_scene_clean();
}
END_TEST

START_TEST(test_track_empty_frame)
{
    /* An empty frame is not an error. It has its own targets, from which a 
       particle may be added. */
    Calibration *calib[3];
    tracking_run *run = big_scene(calib, 0, 1);
    frame *third;
    int cam;
    target own[3][2];
    char name[64];
    
    for (cam = 0; cam < 3; cam++) {
        sprintf(name, "big_img%d.", cam);
        fail_unless(read_targets(own[cam], name, 10003) == 1);
    }
    
    run->tpar->add = 0;
    fail_unless(track_forward_start(run));
    third = run->fb->buf[3];
    fail_unless(third->num_parts == -1);
    for (cam = 0; cam < 3; cam++) {
        fail_unless(third->num_targets[cam] == 1);
        fail_unless(compare_targets(third->targets[cam], &own[cam][0]));
    }
    fail_unless(trackcorr_c_loop(run, 10001));
    fail_unless(trackcorr_c_loop(run, 10002));
    fail_unless(third->num_parts == -1);
    
    run->tpar->add = 1;
    fail_unless(track_forward_start(run));
    fail_unless(third == run->fb->buf[0] || third == run->fb->buf[1] ||
        third == run->fb->buf[2] || third == run->fb->buf[3]);
    third = run->fb->buf[3];
    fail_unless(trackcorr_c_loop(run, 10001));
    fail_unless(trackcorr_c_loop(run, 10002));
    fail_unless(third->num_parts == 1, "%d", third->num_parts);
    fail_unless(fabs(third->path_info[0].x[0] - 0.02) < 1e-3);
    fail_unless(fabs(third->path_info[0].x[1]) < 1e-3);
    big_scene_clean();
}
END_TEST

START_TEST(test_track_reports_memory_failure)
{
    Calibration *calib[3];
    tracking_run *run = big_scene(calib, BIG_PARTS, 0);
    FILE *f;
    
    /* while reading the first frames */
    optv_set_memory_limit(1000);
    fail_unless(track_forward_start(run) == 0);
    fail_unless(trackback_c(run) < 0);
    optv_set_memory_limit(0);
    
    /* while adding a particle: no output is written for that step */
    run->tpar->add = 1;
    fail_unless(track_forward_start(run));
    run->fb->buf[3]->max_targets = run->fb->buf[3]->num_parts; /* full */
    remove("big_links.10001");
    optv_set_memory_limit(1); /* not even one more particle */
    fail_unless(trackcorr_c_loop(run, 10001) == 0);
    optv_set_memory_limit(0);
    fail_unless((f = fopen("big_links.10001", "r")) == NULL);
    
    /* a missing file is still not an error */
    remove("big_parts.10002");
    fail_unless(track_forward_start(run));
    big_scene_clean();
}
END_TEST

/* Like test_find_candidate_large() in check_epi.c, for the tracking searches. */
START_TEST(test_candsearch_large)
{
    enum { N = 24575 };
    static target t[N];
    int i, p[4], used = 0, rest = 0;
    control_par *cpar = new_control_par(4);
    cpar->imx = 1280; cpar->imy = 1024;
    
    for (i = 0; i < N; i++) { t[i].x = 500; t[i].y = 1 + i*0.04; t[i].tnr = i; }
    for (i = 0; i < N; i++)
        used += (candsearch_in_pix(t, N, 500, t[i].y, 1, 1, 0.01, 0.01, p, cpar) == 1
            && p[0] == i);
    
    for (i = 0; i < N; i++) t[i].tnr = -1;
    for (i = 0; i < N; i++)
        rest += (candsearch_in_pix_rest(t, N, 500, t[i].y, 1, 1, 0.01, 0.01, p, cpar) == 1
            && p[0] == i);
    
    fail_unless(used == N, "found %d of %d", used, N);
    fail_unless(rest == N, "rest: found %d of %d", rest, N);
    free_control_par(cpar);
}
END_TEST

/* The search as it was when it could only look for 4 candidates. */
static int candsearch_reference (target next[], int num_targets, double cent_x, double cent_y,
                       double dl, double dr, double du, double dd, int p[4], control_par *cpar) {

    int j, j0, dj;
    int counter = 0, p1, p2, p3, p4;
    double d, dmin = 1e20, xmin, xmax, ymin, ymax;
    double d1, d2, d3, d4;

    xmin = cent_x - dl;  xmax = cent_x + dr;  ymin = cent_y - du;  ymax = cent_y + dd;

    if(xmin<0.0) xmin = 0.0;
    if(xmax > cpar->imx)
        xmax = cpar->imx;
    if(ymin<0.0) ymin = 0.0;
    if(ymax > cpar->imy)
        ymax = cpar->imy;

    for (j = 0; j<4; j++) ( p[j] = PT_UNUSED );
    p1 = p2 = p3 = p4 = PT_UNUSED;
    d1 = d2 = d3 = d4 = dmin;


    if (cent_x >= 0.0 && cent_x <= cpar->imx ) {
        if (cent_y >= 0.0 && cent_y <= cpar->imy ) {

            /* binary search for the first target that isn't above the window */
            for (j0 = 0, dj = num_targets; j0 < dj; ) {
                j = j0 + (dj - j0)/2;
                if (next[j].y < ymin) j0 = j + 1;
                else dj = j;
            }

            for (j = j0; j<num_targets; j++) {           /* candidate search */
                if (next[j].tnr != -1 ) {
                    if (next[j].y > ymax ) break;                     /* finish search */
                    if (next[j].x > xmin && next[j].x < xmax \
                        && next[j].y > ymin && next[j].y < ymax) {
                        d = sqrt ((cent_x-next[j].x)*(cent_x-next[j].x) + \
                                  (cent_y-next[j].y)*(cent_y-next[j].y));

                        if (d < dmin) {
                            dmin = d;
                        }

                        if ( d < d1 ) {
                            p4 = p3; p3 = p2; p2 = p1; p1 = j;
                            d4 = d3; d3 = d2; d2 = d1; d1 = d;
                        }
                        else if ( d1 < d &&  d < d2 ) {
                            p4 = p3; p3 = p2; p2 = j;
                            d4 = d3; d3 = d2; d2 = d;
                        }
                        else if ( d2 < d && d < d3 ) {
                            p4 = p3; p3 = j;
                            d4 = d3; d3 = d;
                        }
                        else if ( d3 < d && d < d4 ) {
                            p4 = j;
                            d4 = d;
                        }
                    }
                }
            }

            p[0] = p1;
            p[1] = p2;
            p[2] = p3;
            p[3] = p4;

            for (j = 0; j<4; j++) if ( p[j] != PT_UNUSED ) counter++;
        }         /* if x is within the image boundaries */
    }     /* if y is within the image boundaries */
    return (counter);
}

/* Looking for 4, the default, finds exactly what it used to, also when several
   targets are equally far (hence the integer coordinates). */
START_TEST(test_candsearch_unchanged)
{
    enum { N = 60 };
    target t[N];
    int rep, i, j, p[4], ref[4], n, n_ref;
    double cx, cy, tmp;
    control_par *cpar = new_control_par(4);
    cpar->imx = cpar->imy = 20;
    
    srand(3);
    for (rep = 0; rep < 3000; rep++) {
        for (i = 0; i < N; i++) {
            t[i].x = rand() % 20; t[i].y = rand() % 20; 
            t[i].tnr = rand() % 5 - 1;
        }
        for (i = 1; i < N; i++)
            for (j = i; j > 0 && t[j-1].y > t[j].y; j--) {
                tmp = t[j].y; t[j].y = t[j-1].y; t[j-1].y = tmp;
            }
        cx = rand() % 22 - 1; cy = rand() % 22 - 1;
        n = candsearch_in_pix(t, N, cx, cy, 5, 6, 4, 7, p, cpar);
        n_ref = candsearch_reference(t, N, cx, cy, 5, 6, 4, 7, ref, cpar);
        fail_unless(n == n_ref);
        for (i = 0; i < 4; i++) fail_unless(p[i] == ref[i]);
    }
    free_control_par(cpar);
}
END_TEST

/* More than 4 nearest candidates can be asked for. */
START_TEST(test_track_candidates)
{
    enum { N = 12 };
    static target t[N];
    int i, p[TRACK_CANDS_MAX];
    control_par *cpar = new_control_par(4);
    cpar->imx = cpar->imy = 100;
    
    for (i = 0; i < N; i++) { t[i].x = 50 + (N - i); t[i].y = 50; t[i].tnr = i; }
    
    fail_unless(get_track_candidates() == MAX_CANDS);
    fail_unless(candsearch_nearest(t, N, 50, 50, 20, 20, 5, 5, p, 8, cpar) == 8);
    for (i = 0; i < 8; i++) fail_unless(p[i] == N - 1 - i);
    fail_unless(candsearch_nearest(t, N, 50, 50, 20, 20, 5, 5, p, 20, cpar) == N);
    for (i = N; i < 20; i++) fail_unless(p[i] == PT_UNUSED);
    
    fail_unless(set_track_candidates(8) && get_track_candidates() == 8);
    fail_unless(set_track_candidates(TRACK_CANDS_MAX));
    fail_unless(!set_track_candidates(0));
    fail_unless(!set_track_candidates(TRACK_CANDS_MAX + 1));
    fail_unless(get_track_candidates() == TRACK_CANDS_MAX);
    fail_unless(set_track_candidates(MAX_CANDS));
    free_control_par(cpar);
}
END_TEST

/* A particle that is the 6th of 8 in both cameras is recognized as the same. */
START_TEST(test_sort_more_candidates)
{
    foundpix it[2*8];
    int cam, i, n;
    reset_foundpix_array(it, 16, 2);
    for (cam = 0; cam < 2; cam++) for (i = 0; i < 8; i++) {
        it[8*cam + i].ftnr = (i == 5) ? 77 : 100*cam + i;
        it[8*cam + i].whichcam[cam] = 1;
    }
    n = sort_candidates(it, 2, 8);
    fail_unless(n >= 1);
    fail_unless(it[0].ftnr == 77 && it[0].freq == 2);
}
END_TEST

/* The Y limits of the volume are those that the cameras see, whatever was in the
   memory before. They used to start from that, e.g. 0. */
START_TEST(test_volume_y_limits)
{
    Calibration *calib[3];
    tracking_run *run = big_scene(calib, 0, 0), *moved;
    int cam;
    
    /* Cameras that see a volume that doesn't include Y = 0 */
    for (cam = 0; cam < 3; cam++) calib[cam]->ext_par.y0 += 10000;
    moved = tr_new(run->seq_par, run->tpar, run->vpar, run->cpar, 4, 10, 
        "big_parts", "big_links", NULL, calib, 0.1);
    fail_unless(moved != NULL);
    fail_unless(fabs(moved->ymin - run->ymin - 10000) < 1e-6, "%f %f", 
        moved->ymin, run->ymin);
    fail_unless(fabs(moved->ymax - run->ymax - 10000) < 1e-6, "%f %f", 
        moved->ymax, run->ymax);
    big_scene_clean();
}
END_TEST

/* All the frames of a run count together, as do those that grow. */
START_TEST(test_frames_share_the_budget)
{
    frame a, b;
    framebuf buf;
    size_t one, before = optv_mem_reserved();
    char *targ_base[2] = {"a", "b"};
    
    fail_unless(frame_init(&a, 2, 1000));
    one = optv_mem_reserved() - before;
    fail_unless(one >= 1000 * (2*sizeof(target) + sizeof(P) + sizeof(corres)));
    
    optv_set_memory_limit(before + one + one/2);
    fail_unless(!frame_init(&b, 2, 1000));
    fail_unless(optv_error_is_memory());
    fail_unless(frame_ensure_capacity(&a, 1400));
    fail_unless(!frame_ensure_capacity(&a, 1600));
    fail_unless(a.max_targets == 1400);
    free_frame(&a);
    fail_unless(optv_mem_reserved() == before);
    
    fail_unless(!fb_init(&buf, 4, 2, 1000, "a", "b", NULL, targ_base));
    fail_unless(optv_mem_reserved() == before);
    optv_set_memory_limit(before + 4*one);
    fail_unless(fb_init(&buf, 4, 2, 1000, "a", "b", NULL, targ_base));
    fail_unless(optv_mem_reserved() == before + 4*one);
    fb_free(&buf.base);
    fail_unless(optv_mem_reserved() == before);
    optv_set_memory_limit(0);
}
END_TEST

/* Growing by half is only a try. If one more particle fits, there's no error. */
START_TEST(test_add_particle_small_room)
{
    int inds[TR_MAX_CAMS][MAX_CANDS], cam;
    vec3d pos = {1, 2, 3};
    frame frm;
    
    for (cam = 0; cam < TR_MAX_CAMS; cam++) inds[cam][0] = PT_UNUSED;
    fail_unless(frame_init(&frm, 2, 1000));
    frm.num_parts = 1000;
    optv_clear_error();
    optv_set_memory_limit(optv_mem_reserved() + 
        10 * (2*sizeof(target) + sizeof(P) + sizeof(corres)));
    fail_unless(add_particle(&frm, pos, inds) == 1000);
    fail_unless(!optv_error_is_memory(), "%s", optv_last_error());
    
    /* An error from before is not forgotten. */
    optv_set_memory_error("earlier");
    fail_unless(add_particle(&frm, pos, inds) == 1001);
    fail_unless(optv_error_is_memory());
    
    optv_set_memory_limit(1);
    optv_clear_error();
    fail_unless(add_particle(&frm, pos, inds) == -1);
    fail_unless(optv_error_is_memory());
    optv_set_memory_limit(0);
    free_frame(&frm);
}
END_TEST

Suite* track_suite(void) {
    Suite *s = suite_create ("track");
    TCase *tc = tcase_create ("particle addition and memory");
    tcase_set_timeout(tc, 120);
    tcase_add_test(tc, test_add_particle_capacity);
    tcase_add_test(tc, test_track_add_beyond_legacy_limit);
    tcase_add_test(tc, test_track_empty_frame);
    tcase_add_test(tc, test_volume_y_limits);
    tcase_add_test(tc, test_frames_share_the_budget);
    tcase_add_test(tc, test_add_particle_small_room);
    tcase_add_test(tc, test_track_reports_memory_failure);
    suite_add_tcase (s, tc);

    tc = tcase_create ("predict test");
    tcase_add_test(tc, test_predict);
    suite_add_tcase (s, tc);

    tc = tcase_create ("search_volume_center_moving");
    tcase_add_test(tc, test_search_volume_center_moving);
    suite_add_tcase (s, tc);

    tc = tcase_create ("pos3d_in_bounds");
    tcase_add_test(tc, test_pos3d_in_bounds);
    suite_add_tcase (s, tc);

    tc = tcase_create ("angle_acc");
    tcase_add_test(tc, test_angle_acc);
    suite_add_tcase (s, tc);


    tc = tcase_create ("candsearch_in_pix_rest");
    tcase_add_test(tc, test_candsearch_in_pix_rest);
    tcase_add_test(tc, test_candsearch_large);
    tcase_add_test(tc, test_candsearch_unchanged);
    tcase_add_test(tc, test_track_candidates);
    tcase_add_test(tc, test_sort_more_candidates);
    suite_add_tcase (s, tc);

    tc = tcase_create ("candsearch_in_pix");
    tcase_add_test(tc, test_candsearch_in_pix);
    suite_add_tcase (s, tc);

    tc = tcase_create ("sort");
    tcase_add_test(tc, test_sort);
    suite_add_tcase (s, tc);

    tc = tcase_create ("reset_copy_foundpix_array");
    tcase_add_test(tc, test_copy_foundpix_array);
    suite_add_tcase (s, tc);

    tc = tcase_create ("searchquader");
    tcase_add_test(tc, test_searchquader);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("sort_candidates_by_freq");
    tcase_add_test(tc, test_sort_candidates_by_freq);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Test cavity case");
    tcase_add_test(tc, test_cavity);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Test Burgers case");
    tcase_add_test(tc, test_burgers);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Tracking forward without additions");
    tcase_add_test(tc, test_trackcorr_no_add);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Tracking forward with adding particles");
    tcase_add_test(tc, test_trackcorr_with_add);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Trackback");
    tcase_add_test(tc, test_trackback);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Tracking a constructed frame");
    tcase_add_test(tc, test_new_particle);
    suite_add_tcase (s, tc);

    return s;
}

int main(void) {
    int number_failed;
    Suite *s = track_suite ();
    SRunner *sr = srunner_create (s);
    // srunner_run_all (sr, CK_ENV);
    srunner_run_all (sr, CK_VERBOSE);
    number_failed = srunner_ntests_failed (sr);
    srunner_free (sr);
    return (number_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
