/*  Unit tests for functions related to the frame buffer. Uses the Check
    framework: http://check.sourceforge.net/
    
    To run it, type "make check" when in the top C directory, src_c/
    If that doesn't run the tests, use the Check tutorial:
    http://check.sourceforge.net/doc/check_html/check_3.html
*/

#include <check.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tracking_frame_buf.h"
#include "optv_mem.h"

START_TEST(test_read_targets)
{
    target tbuf[2]; /* Two targets in the sample target file */
    target t1 = {0, 1127.0000, 796.0000, 13320, 111, 120, 828903, 1};
    target t2 = {1, 796.0000, 809.0000, 13108, 113, 116, 658928, 0};
    
    char *file_base = "testing_fodder/sample_";
    int frame_num = 42;
    int targets_read = 0;
    
    targets_read = read_targets(tbuf, file_base, frame_num);
    fail_unless(targets_read == 2);
    fail_unless(compare_targets(tbuf, &t1));
    fail_unless(compare_targets(tbuf + 1, &t2));
}
END_TEST

START_TEST(test_zero_targets)
{
    /* zero targets should not generate an error value, but just return 0 */
    target tbuf[2]; /* There is extra space, of course. */
    char *file_base = "testing_fodder/sample_";
    int frame_num = 1;
    int targets_read = 0;

    targets_read = read_targets(tbuf, file_base, frame_num);
    fail_unless(targets_read == 0);

}
END_TEST

START_TEST(test_write_targets)
{
    /* Write and read back two targets, make sure they're the same.
    Assumes that read_targets is ok, which is tested separately. */
    
    target tbuf[2]; /* Two targets in the sample target file */
    target t1 = {0, 1127.0000, 796.0000, 13320, 111, 120, 828903, 1};
    target t2 = {1, 796.0000, 809.0000, 13108, 113, 116, 658928, 0};
    
    char *file_base = "testing_fodder/test_";
    int frame_num = 42;
    int num_targets = 2;
    
    tbuf[0] = t1; tbuf[1] = t2;
    fail_unless(write_targets(tbuf, num_targets, file_base, frame_num));
    
    num_targets = read_targets(tbuf, file_base, frame_num);
    fail_unless(num_targets == 2);
    fail_unless(compare_targets(tbuf, &t1));
    fail_unless(compare_targets(tbuf + 1, &t2));
    
    // Leave the test directory clean:
    remove("testing_fodder/test_0042_targets");
}
END_TEST

START_TEST(test_read_path_frame)
{
    corres cor_buf[80];
    P path_buf[80];
    int alt_link;
    
    /* Correct values for particle 3 */
    P path_correct = {
        .x = {45.219, -20.269, 25.946},
        .prev = -1,
        .next = -2,
        .prio = 4, 
        .finaldecis = 1000000.0,
        .inlist = 0.
    };
    for (alt_link = 0; alt_link < POSI; alt_link++) {
        path_correct.decis[alt_link] = 0.0;
        path_correct.linkdecis[alt_link] = -999;
    }
    corres c_correct = { 3, {96, 66, 26, 26} };

    char *file_base = "testing_fodder/rt_is";
    int frame_num = 818;
    int targets_read = 0;
    
    /* Test unlinked frame: */ 
    targets_read = read_path_frame(cor_buf, path_buf, file_base, NULL, NULL,
        frame_num);
    fail_unless(targets_read == 80);
    
    fail_unless(compare_corres(cor_buf + 2, &c_correct), \
        "Got corres: %d, [%d %d %d %d]", cor_buf[2].nr, \
        cor_buf[2].p[0], cor_buf[2].p[1], cor_buf[2].p[2], cor_buf[2].p[3]);
    fail_unless(compare_path_info(path_buf + 2, &path_correct));
    
    /* Test frame with links */
    path_correct.prev = 0;
    path_correct.next = 0;
    path_correct.prio = 0;
    char *linkage_base = "testing_fodder/ptv_is";
    char *prio_base = "testing_fodder/added";
    
    targets_read = read_path_frame(cor_buf, path_buf, file_base, linkage_base,
        prio_base, frame_num);
    fail_unless(targets_read == 80);
    fail_unless(compare_corres(cor_buf + 2, &c_correct), \
        "Got corres: %d, [%d %d %d %d]", cor_buf[2].nr, \
        cor_buf[2].p[0], cor_buf[2].p[1], cor_buf[2].p[2], cor_buf[2].p[3]);
    fail_unless(compare_path_info(path_buf + 2, &path_correct));
}
END_TEST

START_TEST(test_write_path_frame)
{
    corres cor_buf[] = { {1, {96, 66, 26, 26}}, {2, {30, 31, 32, 33}} };
    P path_buf[] = {
        {
        .x = {45.219, -20.269, 25.946},
        .prev = -1,
        .next = -2,
        .prio = 4,
        .finaldecis = 1000000.0,
        .inlist = 0.
        },
        {
        .x = {45.219, -20.269, 25.946},
        .prev = -1,
        .next = -2,
        .prio = 0,
        .finaldecis = 2000000.0,
        .inlist = 1.
        }
    };
    
    char *corres_file_base = "testing_fodder/rt_is";
    char *linkage_file_base = "testing_fodder/ptv_is";
    int frame_num = 42;
    
    fail_unless(write_path_frame(cor_buf, path_buf, 2,\
        corres_file_base, linkage_file_base, NULL, frame_num));
    
    remove("testing_fodder/rt_is.42");
    remove("testing_fodder/ptv_is.42");
}
END_TEST

START_TEST(test_init_frame)
{
    frame frm;
    
    // Dummy things to store in the frame's buffers:
    target t_target;
    corres t_corres;
    P t_path;
    
    int cams = 4;
    int max_targets = 100;
    int cam_ix = 0;
    
    frame_init(&frm, cams, max_targets);
    
    /* Try to write stuff into the allocated memory and see it doesn't
    segfault.*/
    frm.correspond[42] = t_corres;
    frm.path_info[42] = t_path;
    
    for (cam_ix = 0; cam_ix < cams; cam_ix ++) {
        frm.targets[cam_ix][42] = t_target;
    }
    
    fail_unless(frm.num_cams == cams);
    fail_unless(frm.max_targets == max_targets);
}
END_TEST

/* *_frame() are just simple wrappers around *_path_frame and *_targets, so
   we only do a simple write-read cycle. The heavy testing is in the wrapped
   functions. */
START_TEST(test_read_write_frame)
{
    frame frm, readback;
    char* target_files[2] = {
        "testing_fodder/target_test_cam0", "testing_fodder/target_test_cam1"};
    char *corres_base = "testing_fodder/corres_test";
    char *linkage_base = "testing_fodder/ptv_test";
    char *prio_base = "testing_fodder/added_test";
    char namebuf[100]; /* For removals */
    int alt_link;
    
    // Dummy things to store in the frame's buffers:
    target t_target = {0, 1127.0000, 796.0000, 13320, 111, 120, 828903, 1};
    corres t_corres = { 3, {96, 66, 26, 26} };
    P t_path = {
        .x = {45.219, -20.269, 25.946},
        .prev = -1,
        .next = -2,
        .prio = 4,
        .finaldecis = 1000000.0,
        .inlist = 0.
    };
    for (alt_link = 0; alt_link < POSI; alt_link++) {
        t_path.decis[alt_link] = 0.0;
        t_path.linkdecis[alt_link] = -999;
    }
    
    int cams = 2;
    int max_targets = 100;
    int cam_ix = 0;
    int frame_num = 7;
    
    frame_init(&frm, cams, max_targets);
    
    /* Try to write stuff into the allocated memory and see it doesn't
    segfault.*/
    frm.correspond[2] = t_corres;
    frm.path_info[2] = t_path;
    frm.num_parts = 3;
    
    for (cam_ix = 0; cam_ix < cams; cam_ix++) {
        frm.targets[cam_ix][42] = t_target;
        frm.num_targets[cam_ix] = 43;
    }
    /* Zero out the second camera targets, should not complain */
    frm.num_targets[cams - 1] = 0;
    
    fail_unless(write_frame(&frm, corres_base, linkage_base, NULL,
        target_files, frame_num));
    
    frame_init(&readback, cams, max_targets);
    fail_unless(read_frame(&readback, corres_base, NULL, NULL, target_files,
        frame_num));
    
    fail_unless(compare_corres(&t_corres, readback.correspond + 2));
    fail_unless(compare_path_info(&t_path, readback.path_info + 2));
    fail_unless(compare_targets(&t_target, readback.targets[0] + 42));
    
    /* Now read frame with links: */
    t_path.prev = 0;
    t_path.next = 0;
    t_path.prio = 0;
    frm.path_info[2] = t_path;
    
    fail_unless(write_frame(&frm, corres_base, linkage_base, prio_base,
        target_files, frame_num));
    
    frame_init(&readback, cams, max_targets);
    fail_unless(read_frame(&readback, corres_base, linkage_base, prio_base,
        target_files, frame_num));
    
    fail_unless(compare_corres(&t_corres, readback.correspond + 2));
    fail_unless(compare_path_info(&t_path, readback.path_info + 2));
    fail_unless(compare_targets(&t_target, readback.targets[0] + 42));
    
    sprintf(namebuf, "%s.%d", corres_base, frame_num);
    remove(namebuf);
    sprintf(namebuf, "%s.%d", linkage_base, frame_num);
    remove(namebuf);
    sprintf(namebuf, "%s.%d", prio_base, frame_num);
    remove(namebuf);
    remove("testing_fodder/target_test_cam10007_targets");
    remove("testing_fodder/target_test_cam00007_targets");
}
END_TEST

START_TEST(test_read_frame_beyond_initial_capacity)
{
    /* A frame initialized small must grow to fit a frame with many more
       targets than the legacy 20000 limit. */
    frame frm, readback;
    target t = {0, 1.5, 2.5, 4, 2, 2, 100, 3};
    char *target_files[] = {"testing_fodder/big_cam1_", "testing_fodder/big_cam2_"};
    char *corres_base = "testing_fodder/big_corres";
    int cams = 2, big = 30000, frame_num = 9, i;
    char namebuf[100];
    
    frame_init(&frm, cams, big);
    for (i = 0; i < big; i++) {
        t.pnr = i;
        frm.targets[0][i] = t;
        frm.targets[1][i] = t;
    }
    frm.num_targets[0] = frm.num_targets[1] = big;
    frm.num_parts = big;
    
    fail_unless(write_frame(&frm, corres_base, NULL, NULL, target_files,
        frame_num));
    fail_unless(count_targets(target_files[0], frame_num) == big);
    
    frame_init(&readback, cams, 100);
    fail_unless(read_frame(&readback, corres_base, NULL, NULL, target_files,
        frame_num));
    fail_unless(readback.max_targets >= big);
    fail_unless(readback.num_targets[0] == big);
    fail_unless(readback.num_targets[1] == big);
    fail_unless(readback.num_parts == big);
    fail_unless(readback.targets[1][big - 1].pnr == big - 1);
    
    free_frame(&frm);
    free_frame(&readback);
    sprintf(namebuf, "%s.%d", corres_base, frame_num);
    remove(namebuf);
    remove("testing_fodder/big_cam1_0009_targets");
    remove("testing_fodder/big_cam2_0009_targets");
}
END_TEST

START_TEST(test_read_frame_more_records_than_header)
{
    /* Path data is read to the end of file, whatever its header says, so
       capacity must come from the records. */
    frame frm;
    char *target_files[] = {"testing_fodder/few_cam1_", "testing_fodder/few_cam2_"};
    FILE *f;
    int i, records = 50;
    char name[100];

    f = fopen("testing_fodder/few_corres.9", "w");
    fprintf(f, "2\n");
    for (i = 0; i < records; i++)
        fprintf(f, "%d 1.0 2.0 3.0 -1 -1 -1 -1\n", i + 1);
    fclose(f);
    for (i = 0; i < 2; i++) {
        sprintf(name, "%s0009_targets", target_files[i]);
        f = fopen(name, "w"); fprintf(f, "0\n"); fclose(f);
    }
    
    frame_init(&frm, 2, 1);
    fail_unless(read_frame(&frm, "testing_fodder/few_corres", NULL, NULL,
        target_files, 9));
    fail_unless(frm.num_parts == records);
    fail_unless(frm.max_targets >= records);
    free_frame(&frm);

    remove("testing_fodder/few_corres.9");
    for (i = 0; i < 2; i++) {
        sprintf(name, "%s0009_targets", target_files[i]);
        remove(name);
    }
}
END_TEST

START_TEST(test_link_candidates_bounded)
{
    /* More candidates than POSI: no overflow, and the best are kept. */
    P *path = (P *) calloc(1, sizeof(P));
    int i, total = POSI + 200, best = 0;
    
    /* Fitness improves (decreases) with i, so the last ones are best. */
    for (i = 0; i < total; i++)
        register_link_candidate(path, (fitness_t) (total - i), i);
    
    fail_unless(path->inlist == POSI);
    for (i = 1; i < POSI; i++)
        if (path->decis[i] < path->decis[best]) best = i;
    fail_unless(path->linkdecis[best] == total - 1);
    for (i = 0; i < POSI; i++)
        fail_unless(path->linkdecis[i] >= total - POSI);
    
    /* A worse candidate does not displace a kept one. */
    register_link_candidate(path, (fitness_t) 1e6, 77777);
    for (i = 0; i < POSI; i++) fail_unless(path->linkdecis[i] != 77777);
    free(path);
}
END_TEST

/* Particle numbers of 10000 and more used to be read back 4 digits at a time:
   12345 became 1234 and 5. */
START_TEST(test_large_link_numbers)
{
    corres c[3] = {{1, {0, 0, 0, 0}}, {2, {0, 0, 0, 0}}, {3, {0, 0, 0, 0}}};
    static P out[3], in[3];
    int prev[3] = {9999, 12345, 142000}, next[3] = {9998, 29567, 141999};
    int i, with_prio;
    char *prio_base;
    
    for (with_prio = 0; with_prio < 2; with_prio++) {
        prio_base = with_prio ? "testing_fodder/prio_large" : NULL;
        for (i = 0; i < 3; i++) {
            out[i].x[0] = i; out[i].x[1] = 10*i; out[i].x[2] = 100*i;
            out[i].prev = prev[i]; out[i].next = next[i]; out[i].prio = i;
        }
        fail_unless(write_path_frame(c, out, 3, "testing_fodder/rt_large", 
            "testing_fodder/ptv_large", prio_base, 1));
        fail_unless(read_path_frame(c, in, "testing_fodder/rt_large", 
            "testing_fodder/ptv_large", prio_base, 1) == 3);
        
        for (i = 0; i < 3; i++) {
            fail_unless(in[i].prev == prev[i], "prev %d read as %d", prev[i], in[i].prev);
            fail_unless(in[i].next == next[i], "next %d read as %d", next[i], in[i].next);
            fail_unless(in[i].x[2] == 100*i);
            if (with_prio) fail_unless(in[i].prio == i);
        }
    }
    remove("testing_fodder/rt_large.1");
    remove("testing_fodder/ptv_large.1");
    remove("testing_fodder/prio_large.1");
}
END_TEST

/* The tnr of targets is used by the tracker as an array index, so one of a 
   particle that doesn't exist must not survive reading. */
START_TEST(test_read_frame_dangling_numbers)
{
    frame out, in;
    char *targ_base[2] = {"testing_fodder/dang_c1.", "testing_fodder/dang_c2."};
    int cam, i;
    int tnr[6] = {0, 1, 2, 1000000, -2147483647, -1};
    int tnr_expected[6] = {0, 1, -1, -1, -1, -1};
    
    frame_init(&out, 2, 6);
    out.num_parts = 2;
    for (cam = 0; cam < 2; cam++) {
        out.num_targets[cam] = 6;
        for (i = 0; i < 6; i++) {
            out.targets[cam][i].pnr = i;
            out.targets[cam][i].tnr = tnr[i];
        }
    }
    for (i = 0; i < 2; i++) { out.path_info[i].prev = -1; out.path_info[i].next = -2; }
    
    fail_unless(write_frame(&out, "testing_fodder/rt_dang", 
        "testing_fodder/ptv_dang", NULL, targ_base, 1));
    frame_init(&in, 2, 6);
    optv_clear_warning();
    fail_unless(read_frame(&in, "testing_fodder/rt_dang", NULL, NULL, 
        targ_base, 1));
    
    for (cam = 0; cam < 2; cam++) for (i = 0; i < 6; i++) 
        fail_unless(in.targets[cam][i].tnr == tnr_expected[i], 
            "tnr %d read as %d", tnr[i], in.targets[cam][i].tnr);
    fail_unless(optv_last_warning()[0] != 0);
    
    /* A consistent frame is left alone, without a warning. */
    for (cam = 0; cam < 2; cam++) for (i = 0; i < 6; i++) 
        out.targets[cam][i].tnr = (i < 2) ? i : -1;
    fail_unless(write_frame(&out, "testing_fodder/rt_dang", 
        "testing_fodder/ptv_dang", NULL, targ_base, 1));
    optv_clear_warning();
    fail_unless(read_frame(&in, "testing_fodder/rt_dang", NULL, NULL, 
        targ_base, 1));
    fail_unless(in.targets[1][1].tnr == 1);
    fail_unless(optv_last_warning()[0] == 0);
    
    free_frame(&in); free_frame(&out);
    remove("testing_fodder/rt_dang.1"); remove("testing_fodder/ptv_dang.1");
    remove("testing_fodder/dang_c1.0001_targets");
    remove("testing_fodder/dang_c2.0001_targets");
}
END_TEST

/* More particles than the file says, with room for them but not for growing by
   half. */
START_TEST(test_read_frame_small_room)
{
    frame in;
    char *targ_base[1] = {"testing_fodder/small_c1."};
    target t = {0, 1., 2., 3, 1, 1, 9, -1};
    FILE *f;
    int i;
    
    fail_unless((f = fopen("testing_fodder/rt_small.1", "w")) != NULL);
    fprintf(f, "1\n");
    for (i = 0; i < 1005; i++) fprintf(f, "%d 1. 2. 3. -1 -1 -1 -1\n", i + 1);
    fclose(f);
    fail_unless(write_targets(&t, 1, targ_base[0], 1));
    
    fail_unless(frame_init(&in, 1, 1000));
    optv_set_memory_limit(optv_mem_reserved() + 
        10 * (sizeof(target) + sizeof(P) + sizeof(corres)));
    fail_unless(read_frame(&in, "testing_fodder/rt_small", NULL, NULL, targ_base, 
        1), "%s", optv_last_error());
    fail_unless(in.num_parts == 1005);
    optv_set_memory_limit(0);
    free_frame(&in);
    remove("testing_fodder/rt_small.1");
    remove("testing_fodder/small_c1.0001_targets");
}
END_TEST

/* The functions that are given the size of the buffer don't write past it, also
   if the file holds more than expected; the old ones are kept for compatibility. */
START_TEST(test_read_into_buffer_of_given_size)
{
    static target out[5], buf[8], *alloc;
    static corres cor[8];
    static P path[8];
    frame frm;
    int i;
    char *targ_base[1] = {"testing_fodder/sized_c1."};
    
    for (i = 0; i < 5; i++) { out[i].pnr = i; out[i].x = i; out[i].tnr = -1; }
    fail_unless(write_targets(out, 5, targ_base[0], 1));
    
    for (i = 0; i < 8; i++) buf[i].pnr = -77;
    optv_clear_error();
    fail_unless(read_targets_n(buf, 3, targ_base[0], 1) == -1);
    fail_unless(strstr(optv_last_error(), "5 targets") != NULL, "%s", optv_last_error());
    for (i = 3; i < 8; i++) fail_unless(buf[i].pnr == -77, "written at %d", i);
    fail_unless(read_targets_n(buf, 5, targ_base[0], 1) == 5);
    fail_unless(buf[4].pnr == 4 && buf[5].pnr == -77);
    
    fail_unless(read_targets_alloc(targ_base[0], 1, &alloc) == 5);
    fail_unless(alloc[4].pnr == 4 && alloc[4].x == 4.);
    free(alloc);
    fail_unless(read_targets_alloc("testing_fodder/no_such_", 1, &alloc) == -1);
    fail_unless(alloc == NULL);
    
    /* particles */
    frame_init(&frm, 1, 5);
    frm.num_parts = 5;
    for (i = 0; i < 5; i++) { frm.path_info[i].prev = -1; frm.path_info[i].next = -2; }
    fail_unless(write_frame(&frm, "testing_fodder/rt_sized", "testing_fodder/ptv_sized",
        NULL, targ_base, 2));
    for (i = 0; i < 8; i++) cor[i].nr = -77;
    optv_clear_error();
    fail_unless(read_path_frame_n(cor, path, 3, "testing_fodder/rt_sized", NULL, 
        NULL, 2) == -1);
    fail_unless(optv_last_error()[0] != 0);
    for (i = 3; i < 8; i++) fail_unless(cor[i].nr == -77, "written at %d", i);
    fail_unless(read_path_frame_n(cor, path, 5, "testing_fodder/rt_sized", NULL, 
        NULL, 2) == 5);
    fail_unless(cor[5].nr == -77);
    free_frame(&frm);
    
    remove("testing_fodder/sized_c1.0001_targets");
    remove("testing_fodder/sized_c1.0002_targets");
    remove("testing_fodder/rt_sized.2");
    remove("testing_fodder/ptv_sized.2");
}
END_TEST

/* A header that promises more than the file can hold isn't believed. */
START_TEST(test_read_alloc_false_header)
{
    target *alloc;
    FILE *f = fopen("testing_fodder/false_c1.0001_targets", "w");
    fprintf(f, "1000000000\n0 1. 2. 3 1 1 9 -1\n");
    fclose(f);
    fail_unless(read_targets_alloc("testing_fodder/false_c1.", 1, &alloc) == -1);
    fail_unless(alloc == NULL);
    fail_unless(strstr(optv_last_error(), "too short") != NULL, "%s", 
        optv_last_error());
    remove("testing_fodder/false_c1.0001_targets");
}
END_TEST

Suite* fb_suite(void) {
    Suite *s = suite_create ("Frame Buffer");

    TCase *tc_trt = tcase_create ("Read targets");
    tcase_add_test(tc_trt, test_read_targets);
    suite_add_tcase (s, tc_trt);

    tc_trt = tcase_create ("Read zero targets");
    tcase_add_test(tc_trt, test_zero_targets);
    suite_add_tcase (s, tc_trt);
    
    TCase *tc_twt = tcase_create ("Write targets");
    tcase_add_test(tc_twt, test_write_targets);
    suite_add_tcase (s, tc_twt);

    TCase *tc_trpf = tcase_create ("Read path frame");
    tcase_add_test(tc_trpf, test_read_path_frame);
    suite_add_tcase (s, tc_trpf);

    TCase *tc_twpf = tcase_create ("Write path frame");
    tcase_add_test(tc_twpf, test_write_path_frame);
    suite_add_tcase (s, tc_twpf);

    TCase *tc_tcf = tcase_create ("Create frame");
    tcase_add_test(tc_tcf, test_init_frame);
    suite_add_tcase (s, tc_tcf);
    
    TCase *tc_trwf = tcase_create ("Write/read frame");
    tcase_add_test(tc_trwf, test_read_write_frame);
    tcase_add_test(tc_trwf, test_read_frame_beyond_initial_capacity);
    tcase_add_test(tc_trwf, test_read_frame_more_records_than_header);
    tcase_add_test(tc_trwf, test_link_candidates_bounded);
    tcase_add_test(tc_trwf, test_large_link_numbers);
    tcase_add_test(tc_trwf, test_read_into_buffer_of_given_size);
    tcase_add_test(tc_trwf, test_read_alloc_false_header);
    tcase_add_test(tc_trwf, test_read_frame_small_room);
    tcase_add_test(tc_trwf, test_read_frame_dangling_numbers);
    suite_add_tcase (s, tc_trwf);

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

