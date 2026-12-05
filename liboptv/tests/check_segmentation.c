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
        .num_cams = 4, .gvthres = (int[]){250, 100, 20, 20},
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
        .num_cams = 4, .gvthres = (int[]){250, 100, 20, 20},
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
        .num_cams = 4, .gvthres = (int[]){250, 100, 20, 20}, .discont = 5,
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
        .num_cams = 4, .gvthres = (int[]){250, 100, 20, 20}, .discont = 5,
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

/* Into a buffer of a given size, at most that many targets are written. */
START_TEST(test_into_buffer_of_given_size)
{
    int imx = 64, i, which, n;
    unsigned char *img = (unsigned char *) calloc(imx*imx, 1);
    target_par par = {.num_cams = 4, .discont = 5, .gvthres = (int[]){50, 50, 50, 50}, .nnmin = 1, .nnmax = 50, .nxmin = 1, .nxmax = 20, .nymin = 1, .nymax = 20, .sumg_min = 1, .cr_sz = 1};
    control_par *cpar = new_control_par(1);
    target buf[30];
    
    cpar->imx = cpar->imy = imx;
    for (i = 0; i < 10; i++) img[(5 + 5*i)*imx + 5 + 5*i] = 200;
    
    for (which = 0; which < 2; which++) {
        for (i = 0; i < 30; i++) buf[i].pnr = -77;
        optv_clear_error();
        n = which ? peak_fit_n(img, &par, 0, imx, 0, imx, cpar, 0, buf, 4) :
            targ_rec_n(img, &par, 0, imx, 0, imx, cpar, 0, buf, 4);
        fail_unless(n == -1, "%d", n);
        fail_unless(strstr(optv_last_error(), "room for 4") != NULL, "%s", 
            optv_last_error());
        for (i = 4; i < 30; i++) fail_unless(buf[i].pnr == -77, "written at %d", i);
        
        n = which ? peak_fit_n(img, &par, 0, imx, 0, imx, cpar, 0, buf, 10) :
            targ_rec_n(img, &par, 0, imx, 0, imx, cpar, 0, buf, 10);
        fail_unless(n == 10, "%d", n);
        fail_unless(buf[10].pnr == -77);
    }
    free(img);
    free_control_par(cpar);
}
END_TEST

/* Pixel numbers beyond those of a short, in both directions. They used to wrap, 
   so that pixels elsewhere, or outside of the image, were used. */
START_TEST(test_large_image)
{
    int which, turn, n, imx, imy, x, y;
    unsigned char *img;
    target_par par = {.num_cams = 4, .discont = 5, .gvthres = (int[]){50, 50, 50, 50}, .nnmin = 1, .nnmax = 50, .nxmin = 1, .nxmax = 20, .nymin = 1, .nymax = 20, .sumg_min = 1, .cr_sz = 1};
    control_par *cpar = new_control_par(1);
    target *t;
    
    for (turn = 0; turn < 2; turn++) {
        imx = turn ? 40 : 70000;
        imy = turn ? 70000 : 40;
        x = turn ? 10 : 69000;
        y = turn ? 69000 : 2;
        cpar->imx = imx; cpar->imy = imy;
        img = (unsigned char *) calloc(imx*imy, 1);
        img[y*imx + x] = img[y*imx + x + 1] = img[(y + 1)*imx + x] = 200;
        
        for (which = 0; which < 2; which++) {
            n = which ? 
                peak_fit_alloc(img, &par, 0, imx, 0, imy, cpar, 0, &t) :
                targ_rec_alloc(img, &par, 0, imx, 0, imy, cpar, 0, &t);
            fail_unless(n == 1, "%d targets in place of 1 (%d, %d)", n, turn, which);
            fail_unless(t[0].n == 3 && t[0].nx == 2 && t[0].ny == 2);
            fail_unless(t[0].x > x && t[0].x < x + 2, "x = %f", t[0].x);
            fail_unless(t[0].y > y && t[0].y < y + 2, "y = %f", t[0].y);
            free(t);
        }
        free(img);
    }
    free_control_par(cpar);
}
END_TEST

/* The budget is of all that is held together: the image copy and labels, the 
   peaks and the targets. */
START_TEST(test_budget_is_of_the_total)
{
    int imx = 400, i, n, which;
    unsigned char *img = (unsigned char *) calloc(imx*imx, 1);
    target_par par = {.num_cams = 4, .discont = 5, .gvthres = (int[]){50, 50, 50, 50}, .nnmin = 1, .nnmax = 50, .nxmin = 1, .nxmax = 20, .nymin = 1, .nymax = 20, .sumg_min = 1, .cr_sz = 1};
    control_par *cpar = new_control_par(1);
    target *t;
    size_t limit, needed, before = optv_mem_reserved();
    
    cpar->imx = cpar->imy = imx;
    for (i = 0; i < imx*imx; i++) 
        if ((i % imx) % 2 && (i / imx) % 2) img[i] = 200;
    
    for (which = 0; which < 2; which++) {
        n = -1;
        for (limit = 10000; n < 0 && limit < 100000000; limit += 20000) {
            optv_set_memory_limit(before + limit);
            n = which ? 
                peak_fit_alloc(img, &par, 0, imx, 0, imx, cpar, 0, &t) :
                targ_rec_alloc(img, &par, 0, imx, 0, imx, cpar, 0, &t);
            fail_unless(optv_mem_reserved() == before);
            if (n < 0) fail_unless(optv_error_is_memory());
        }
        fail_unless(n > 30000, "%d", n);
        needed = n*sizeof(target) + imx*imx*(which ? sizeof(int) : 1) +
            (which ? n*sizeof(peak) : 0);
        fail_unless(limit >= needed, "%d accepted with %d of %d bytes", which,
            (int) limit, (int) needed);
        free(t);
    }
    optv_set_memory_limit(0);
    free(img);
    free_control_par(cpar);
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
    tcase_add_test(tc, test_budget_is_of_the_total);
    tcase_add_test(tc, test_large_image);
    tcase_add_test(tc, test_into_buffer_of_given_size);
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

