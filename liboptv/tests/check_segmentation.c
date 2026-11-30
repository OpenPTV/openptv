/* Unit tests for reading and writing parameter files. */

#include <check.h>
#include <stdlib.h>
#include <string.h>
#include "segmentation.h"
#include "tracking_frame_buf.h"


START_TEST(test_peak_fit)
{
    int ntargets; 
    unsigned char img[25] = {
         0,   0,   0,   0, 0,
         0, 255, 255, 255, 0,
         0, 255, 255, 255, 0,
         0, 255, 255, 255, 0,
         0,   0,   0,   0, 0
    };
    
    target pix[1024];
    
    control_par cpar = {
        .imx = 5,
        .imy = 5,
    }; 


    target_par targ_par= { 
        .gvthres = {250, 100, 20, 20}, 
        .discont = 5,
        .nnmin = 1, .nnmax = 10,
        .nxmin = 1, .nxmax = 10,
        .nymin = 1, .nymax = 10, 
        .sumg_min = 12, 
        .cr_sz = 13 };
    
                
   ntargets = peak_fit(img, &targ_par, 0, cpar.imx, 0, cpar.imy, &cpar, 0, pix);
   fail_unless(ntargets == 1);
   fail_unless(pix[0].n == 9);
   
   /* test the two objects */
     unsigned char img1[25] = {
         0,   0,   0,   0, 0,
         0, 255, 0, 0, 0,
         0, 0, 0, 0, 0,
         0, 0, 0, 251, 0,
         0,   0,   0,   0, 0
    };
   ntargets = peak_fit(img1, &targ_par, 0, cpar.imx, 0, cpar.imy, &cpar, 1, 
        pix);
   fail_unless(ntargets == 2);
   
   targ_par.gvthres[1] = 252; 
   ntargets = peak_fit((unsigned char *)img1, &targ_par, 0, cpar.imx, 
        0, cpar.imy, &cpar, 1, pix);
   fail_unless(ntargets == 1);

}
END_TEST

START_TEST(test_targ_rec)
{
    int ntargets; 
    unsigned char img[25] = {
         0,   0,   0,   0, 0,
         0, 255, 255, 255, 0,
         0, 255, 255, 255, 0,
         0, 255, 255, 255, 0,
         0,   0,   0,   0, 0
    };
    
    target pix[1024];
    
    control_par cpar = {
        .imx = 5,
        .imy = 5,
    }; 


    target_par targ_par= { 
        .gvthres = {250, 100, 20, 20}, 
        .discont = 5,
        .nnmin = 1, .nnmax = 10,
        .nxmin = 1, .nxmax = 10,
        .nymin = 1, .nymax = 10, 
        .sumg_min = 12, 
        .cr_sz = 13 };
    
                
    ntargets = targ_rec (img, &targ_par, 0, cpar.imx, 0, cpar.imy, &cpar, 0, pix);
    fail_unless(ntargets == 1);
    fail_unless(pix[0].n == 9);
    fail_unless(pix[0].tnr == CORRES_NONE);
   
    /* test the two objects */
    unsigned char img1[25] = {
         0,   0,   0,   0, 0,
         0, 255, 0, 0, 0,
         0, 0, 0, 0, 0,
         0, 0, 0, 251, 0,
         0,   0,   0,   0, 0
    };
    ntargets = targ_rec (img1, &targ_par, 0, cpar.imx, 0, cpar.imy, &cpar, 1, 
        pix);
    fail_unless(ntargets == 2);
   
    targ_par.gvthres[1] = 252; 
    ntargets = targ_rec ((unsigned char *)img1, &targ_par, 0, cpar.imx, 
        0, cpar.imy, &cpar, 1, pix);
    fail_unless(ntargets == 1);

    /* Trip a segfault writing over the edge. */
    img1[4*cpar.imx+4] = 255;
    ntargets = targ_rec (img1, &targ_par, 0, cpar.imx, 0, cpar.imy, &cpar, 1,
        pix);
    /* If execution reached here, test passed. */
}
END_TEST



START_TEST(test_many_targets)
{
    /* More targets than the legacy 20000-target buffer, more peaks than the
       legacy 4096 peak array, and more labels than fit in a short. */
    int imx = 700, imy = 700, i, j, expected = 0, n;
    unsigned char *img = (unsigned char *) calloc(imx * imy, 1);
    target *pix = NULL;
    control_par cpar = { .imx = 700, .imy = 700 };
    target_par targ_par = { 
        .gvthres = {250, 100, 20, 20}, .discont = 5,
        .nnmin = 1, .nnmax = 10, .nxmin = 1, .nxmax = 10,
        .nymin = 1, .nymax = 10, .sumg_min = 12, .cr_sz = 13 };
    
    for (i = 3; i < imy - 3; i += 3) {
        for (j = 3; j < imx - 3; j += 3) {
            img[i*imx + j] = 255;
            expected++;
        }
    }
    fail_unless(expected > 40000);
    
    n = targ_rec_alloc(img, &targ_par, 0, imx, 0, imy, &cpar, 0, &pix);
    fail_unless(n == expected, "targ_rec_alloc found %d of %d", n, expected);
    fail_unless(pix[n - 1].pnr == n - 1);
    free(pix);
    
    n = peak_fit_alloc(img, &targ_par, 0, imx, 0, imy, &cpar, 0, &pix);
    fail_unless(n == expected, "peak_fit_alloc found %d of %d", n, expected);
    free(pix);
    free(img);
}
END_TEST

START_TEST(test_segmentation_budget)
{
    /* A too small memory budget fails cleanly, with advice, not a crash. */
    int imx = 200, imy = 200, n;
    unsigned char *img = (unsigned char *) calloc(imx * imy, 1);
    target *pix = NULL;
    control_par cpar = { .imx = 200, .imy = 200 };
    target_par targ_par = { 
        .gvthres = {250, 100, 20, 20}, .discont = 5,
        .nnmin = 1, .nnmax = 10, .nxmin = 1, .nxmax = 10,
        .nymin = 1, .nymax = 10, .sumg_min = 12, .cr_sz = 13 };
    
    optv_clear_error();
    optv_set_memory_limit(1000);
    n = peak_fit_alloc(img, &targ_par, 0, imx, 0, imy, &cpar, 0, &pix);
    optv_set_memory_limit(0);
    
    fail_unless(n == -1);
    fail_unless(pix == NULL);
    fail_unless(strstr(optv_last_error(), "memory") != NULL);
    optv_clear_error();
    free(img);
}
END_TEST

Suite* fb_suite(void) {
    Suite *s = suite_create ("Segmentation");
    
    TCase *tc = tcase_create ("Target recording");
    tcase_add_test(tc, test_targ_rec);
    tcase_add_test(tc, test_many_targets);
    tcase_add_test(tc, test_segmentation_budget);
    suite_add_tcase (s, tc);

    tc = tcase_create ("Peak Fitting");
    tcase_add_test(tc, test_peak_fit);
    suite_add_tcase (s, tc);
    
    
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

