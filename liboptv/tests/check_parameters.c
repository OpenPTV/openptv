/* Unit tests for reading and writing parameter files. */

#include <check.h>
#include <stdlib.h>
#include <stdio.h>
#include "parameters.h"

START_TEST(test_read_write_compare_targ_rec_par)
{
    char
    filename_read[]  = "testing_fodder/parameters/targ_rec_all_different_fields.par",
    filename_write[] = "testing_fodder/parameters/targ_out_read.par";

    target_par targ_correct= {
        .num_cams = 4,
        .gvthres = (int[]){1, 2, 3, 4},
        .discont = 5,
        .nnmin = 6, .nnmax = 7,
        .nxmin = 8, .nxmax = 9,
        .nymin = 10, .nymax = 11,
        .sumg_min = 12,
        .cr_sz = 13 };

    target_par *targ_read = read_target_par(filename_read, 4);
    target_par *targ_written;
    fail_unless(compare_target_par(&targ_correct, targ_read));

    write_target_par(targ_read, filename_write);
    targ_written = read_target_par(filename_write, 4);
    fail_unless(compare_target_par(&targ_correct, targ_written));

    free_target_par(targ_written);
    free_target_par(targ_read);
    remove(filename_write);
}
END_TEST

START_TEST(test_target_par_dynamic_threshold_roundtrip)
{
    char filename_write[] = "testing_fodder/parameters/targ_out_two_cams.par";
    target_par *targ = new_target_par(2);
    target_par *targ_read;

    targ->gvthres[0] = 10;
    targ->gvthres[1] = 20;
    targ->discont = 5;
    targ->nnmin = 1;
    targ->nnmax = 50;
    targ->nxmin = 1;
    targ->nxmax = 20;
    targ->nymin = 1;
    targ->nymax = 20;
    targ->sumg_min = 1;
    targ->cr_sz = 1;

    target_par *legacy = read_target_par(
        "testing_fodder/parameters/targ_rec_all_different_fields.par", 2);
    fail_unless(legacy != NULL);
    fail_unless(legacy->gvthres[0] == 1);
    fail_unless(legacy->gvthres[1] == 2);
    fail_unless(legacy->discont == 5);
    free_target_par(legacy);

    write_target_par(targ, filename_write);
    targ_read = read_target_par(filename_write, 2);
    fail_unless(targ_read != NULL);
    fail_unless(compare_target_par(targ, targ_read));

    free_target_par(targ_read);
    free_target_par(targ);
    remove(filename_write);
}
END_TEST

START_TEST(test_read_compare_mm_np_par)
{
	mm_np mm1,mm2;

	mm1.nlay=2;
	mm1.n1=3.1;
	mm1.n2[0]=3.8;
	mm1.n2[1]=3.8;
	mm1.n2[2]=3.8;
	mm1.d[0]=3.7;
	mm1.d[1]=0;
	mm1.d[2]=0;
	mm1.n3=3.6;

	mm2.nlay=3;
	mm2.n1=3.2;
	mm2.n2[0]=3.3;
	mm2.n2[1]=3.3;
	mm2.n2[2]=3.3;
	mm2.d[0]=3.4;
	mm2.d[1]=0;
	mm2.d[2]=0;
	mm2.n3=3.5;

	fail_if (compare_mm_np(&mm1,&mm2) == 1);
}
END_TEST


START_TEST(test_read_compare_sequence_par)
{
    int cam;
    char fname[SEQ_FNAME_MAX_LEN];
    char test_file_path[]="testing_fodder/parameters/sequence.par";
    sequence_par *seqp;
    int num_cams = 4;
    seqp = read_sequence_par(test_file_path, num_cams);

    for (cam = 0; cam < num_cams; cam++) {
        printf("%s", seqp->img_base_name[cam]);
        sprintf(fname, "dumbbell/cam%d_Scene77_", cam + 1);
        fail_unless(strncmp(fname, seqp->img_base_name[cam],
            SEQ_FNAME_MAX_LEN - 1) == 0);
    }
    fail_unless(seqp->first == 497);
    fail_unless(seqp->last == 597);

    sequence_par *seqp2 = read_sequence_par(test_file_path, num_cams);
    fail_unless(compare_sequence_par(seqp, seqp2));
    seqp2->first = -999;
    fail_unless(!compare_sequence_par(seqp, seqp2));
}
END_TEST

START_TEST(test_read_track_par)
{
    track_par tpar_correct = {
        0.4, 120, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0, 0., 0., 0., 0., 1. 
    };
    
    track_par *tpar;
    tpar = read_track_par("testing_fodder/parameters/track.par");
    
    fail_unless(compare_track_par(tpar, &tpar_correct));
}
END_TEST

START_TEST(test_read_volume_par)
{
    volume_par vpar_correct = {
        {-250., 250.}, {-100., -100.}, {100., 100.}, 0.01, 0.3, 0.3, 0.01, 1, 33
    };
    
    volume_par *vpar;
    vpar = read_volume_par("testing_fodder/parameters/criteria.par");
    
    fail_unless(compare_volume_par(vpar, &vpar_correct));
}
END_TEST

START_TEST(test_read_control_par)
{
    int cam;
    char img_format[] = "dumbbell/cam%d_Scene77_4085";
    char cal_format[] = "cal/cam%d.tif";
    control_par cpar_correct, *cpar;
    
    cpar_correct.num_cams = 4;
    cpar_correct.img_base_name = (char **) malloc(4*sizeof(char *));
    cpar_correct.cal_img_base_name = (char **) malloc(4*sizeof(char *));
    cpar_correct.mm = (mm_np *) malloc(sizeof(mm_np));
    
    
    for (cam = 0; cam < 4; cam++) {
        cpar_correct.img_base_name[cam] = 
            (char *) malloc((strlen(img_format) + 1) * sizeof(char));
        sprintf(cpar_correct.img_base_name[cam], img_format, cam + 1);
        
        cpar_correct.cal_img_base_name[cam] = 
            (char *) malloc((strlen(cal_format) + 1) * sizeof(char));
        sprintf(cpar_correct.cal_img_base_name[cam], cal_format, cam + 1);
    }
    
    cpar_correct.hp_flag = 1;
    cpar_correct.allCam_flag = 0;
    cpar_correct.tiff_flag = 1;
    cpar_correct.imx = 1280;
    cpar_correct.imy = 1024;
    cpar_correct.pix_x  = 0.017;
    cpar_correct.pix_y = 0.017;
    cpar_correct.chfield = 0;
    cpar_correct.mm->n1 = 1;
    cpar_correct.mm->n2[0] = 1.49;
    cpar_correct.mm->n3 = 1.33;
    cpar_correct.mm->d[0] = 5;
    cpar_correct.mm->nlay = 1;
  
    cpar = read_control_par("testing_fodder/parameters/ptv.par");
    fail_unless(compare_control_par(cpar, &cpar_correct));
}
END_TEST

Suite* fb_suite(void) {
    Suite *s = suite_create ("Parameters handling");

    TCase *tc = tcase_create ("Read compare sequence parameters");
    tcase_add_test(tc, test_read_compare_sequence_par);
    suite_add_tcase (s, tc);
    
    tc = tcase_create ("Read tracking parameters");
    tcase_add_test(tc, test_read_track_par);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Read illuminated volume parameters");
    tcase_add_test(tc, test_read_volume_par);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Read control parameters");
    tcase_add_test(tc, test_read_control_par);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Read compare mm_np parameters");
    tcase_add_test(tc, test_read_compare_mm_np_par);
    suite_add_tcase (s, tc);

    tc = tcase_create("Read write compare target recognition parameters");
    tcase_add_test(tc, test_read_write_compare_targ_rec_par);
    suite_add_tcase(s, tc);

    tc = tcase_create("Dynamic target threshold arrays");
    tcase_add_test(tc, test_target_par_dynamic_threshold_roundtrip);
    suite_add_tcase(s, tc);

    return s;
}

int main(void) {
    int number_failed;
    Suite *s = fb_suite ();
    SRunner *sr = srunner_create (s);
    srunner_run_all (sr, CK_ENV);
    number_failed = srunner_ntests_failed (sr);
    srunner_free (sr);
    return (number_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

