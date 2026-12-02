/*  Unit tests for the 3D tracking (track3d_loop). Uses the Check framework.
    This is a copy of check_track.c, but calls track3d_loop instead of trackcorr_c_loop.
    Copyright 2025 OpenPTV contributors
*/

#include <check.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <dirent.h>
#include <math.h>
#include <time.h>
#include "track.h"
#include "track3d.h"
#include "optv_mem.h"
#include <string.h>
#include "calibration.h"
#include <sys/types.h>
#include <sys/stat.h>
#include <limits.h>

#define EPS 1E-5

// Helper functions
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
            file_name[255] = '\0'; // Ensure null termination
            strncat(file_name, dp->d_name, 255 - strlen(file_name) - 1); // Adjust size for remaining space
            in_f = fopen(file_name, "r");
            strncpy(file_name, dest, 255);
            file_name[255] = '\0'; // Ensure null termination
            strncat(file_name, dp->d_name, 255 - strlen(file_name) - 1); // Adjust size for remaining space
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
    return 0;
}

int empty_res_dir() {
    DIR *dirp;
    struct dirent *dp;
    int errno;
    char file_name[256];
    dirp = opendir("res/");
    while (dirp) {
        errno = 0;
        if ((dp = readdir(dirp)) != NULL) {
            if (dp->d_name[0] == '.') continue;
            strncpy(file_name, "res/", 255);
            strncat(file_name, dp->d_name, 255);
            remove(file_name);
        } else {
            closedir(dirp);
            return 1;
        }
    }
    return 0;
}

START_TEST(test_track3d_no_add)
{
     tracking_run *run;
    int step;
    Calibration *calib[3];
    control_par *cpar;
    char cwd[PATH_MAX];


    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        printf("Current working directory: %s\n", cwd);
    } else {
        perror("getcwd() error");
    }  
    

    chdir("testing_fodder/track");
    // chdir("testing_fodder/track");
    copy_res_dir("res_orig/", "res/");
    copy_res_dir("img_orig/", "img/");

    printf("----------------------------\n");
    printf("Test tracking multiple files 2 cameras, 1 particle\n");
    cpar = read_control_par("parameters/ptv.par");
    read_all_calibration(calib, cpar->num_cams);

    run = tr_new_legacy("parameters/sequence.par",
        "parameters/track.par", "parameters/criteria.par",
        "parameters/ptv.par", calib);
    run->tpar->add = 0;



    track_forward_start(run);
    track3d_loop(run, run->seq_par->first);

    for (step = run->seq_par->first + 1; step < run->seq_par->last; step++) {
        track3d_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);

    empty_res_dir();
    
    int range = run->seq_par->last - run->seq_par->first;
    double npart, nlinks;
    
    /* average of all steps */
    npart = (double)run->npart / range;
    nlinks = (double)run->nlinks / range;

    printf("npart: %d\n", run->npart);
    printf("nlinks: %d\n", run->nlinks);
    
    ck_assert_msg(fabs(npart - 0.8)<EPS,
                  "Was expecting npart == 208/210 but found %f \n", npart);
    ck_assert_msg(fabs(nlinks - 0.8)<EPS,
                  "Was expecting nlinks == 198/210 but found %f \n", nlinks);
    

    // ...existing code...
}
END_TEST


START_TEST(track3d_test_cavity)
{
    tracking_run *run;
    Calibration *calib[4];
    control_par *cpar;
    int step;
    struct stat st = {0};
    char cwd[PATH_MAX];
    
    
    printf("----------------------------\n");
    printf("Test cavity case \n");

    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        printf("Current working directory: %s\n", cwd);
    } else {
        perror("getcwd() error");
    }  
    
    chdir("testing_fodder/test_cavity");  // after another test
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
        track3d_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    ck_assert_msg(run->npart == 672+699+711,
                  "Was expecting npart == 2082 but found %d \n", run->npart);
    ck_assert_msg(run->nlinks >= 132+176+144,
                  "Was expecting nlinks >= 452 found %ld \n", run->nlinks);

    
    empty_res_dir();
}
END_TEST

START_TEST(track3d_test_burgers)
{
    tracking_run *run;
    Calibration *calib[4];
    control_par *cpar;
    int status, step;
    struct stat st = {0};
    char cwd[PATH_MAX];



    printf("----------------------------\n");
    printf("Test Burgers vortex case with track3d \n");


    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        printf("Current working directory: %s\n", cwd);
    } else {
        perror("getcwd() error");
    }


    chdir("testing_fodder/burgers");

    // chdir("testing_fodder/burgers");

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

    printf("num cams in run is %d\n", run->cpar->num_cams);
    printf("add particle is %d\n", run->tpar->add);

    track_forward_start(run);
    for (step = run->seq_par->first; step < run->seq_par->last; step++) {
        track3d_loop(run, step);
    }
    trackcorr_c_finish(run, run->seq_par->last);
    printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    ck_assert_msg(run->npart == 19,
                  "Was expecting npart == 19 but found %d \n", run->npart);
    ck_assert_msg(run->nlinks == 18,
                  "Was expecting nlinks == 18 found %ld \n", run->nlinks);


    // run = tr_new_legacy("parameters/sequence.par",
    //     "parameters/track.par", "parameters/criteria.par",
    //     "parameters/ptv.par", calib);

    // run->tpar->add = 1;
    // printf("changed add particle to %d\n", run->tpar->add);

    // track_forward_start(run);
    // for (step = run->seq_par->first; step < run->seq_par->last; step++) {
    //     track3d_loop(run, step);
    // }
    // trackcorr_c_finish(run, run->seq_par->last);
    // printf("total num parts is %d, num links is %d \n", run->npart, run->nlinks);

    // // ck_assert_msg(run->npart == 20,
    // //               "Was expecting npart == 20 but found %d \n", run->npart);
    // // ck_assert_msg(run->nlinks ==20,
    // //               "Was expecting nlinks == 20 but found %d \n", run->nlinks);

    empty_res_dir();

}
END_TEST


/* With more candidates than there is room for, the nearest are taken. It used
   to be the first by particle number, so the right one could be left out. */
START_TEST(test_candidates_in_3d_nearest)
{
    frame frm;
    vec3d pos = {0, 0, 0};
    double dist[8] = {5, 3, 7, 1, 6, 2, 8, 4};
    int i, ind[8];
    
    frame_init(&frm, 1, 8);
    frm.num_parts = 8;
    for (i = 0; i < 8; i++) {
        frm.path_info[i].x[0] = dist[i]; 
        frm.path_info[i].x[1] = frm.path_info[i].x[2] = 0;
    }
    
    fail_unless(find_candidates_in_3d(&frm, pos, 10, 10, 10, ind, 4) == 4);
    for (i = 0; i < 4; i++) 
        fail_unless(dist[ind[i]] <= 4, "took the one at distance %f", dist[ind[i]]);
    
    /* When there is room for all, they come by particle number, as ever. */
    fail_unless(find_candidates_in_3d(&frm, pos, 4.5, 10, 10, ind, 4) == 4);
    fail_unless(ind[0] == 1 && ind[1] == 3 && ind[2] == 5 && ind[3] == 7);
    free_frame(&frm);
}
END_TEST

/* The linking as it was before the search grid, for comparison. */
static int reference_link_frames(frame *prev, frame *curr, frame *next, track_par *tpar) {
    int i, d, k;
    int orig_parts = curr->num_parts;
    int cand_indices[TRACK_CANDS_MAX];
    float decis[TRACK_CANDS_MAX];
    int linkdecis[TRACK_CANDS_MAX];
    vec3d predicted, vel;
    int nvel;
    int count1 = 0;  // Count of links established in level 1

    double dx = tpar->dvxmax;
    double dy = tpar->dvymax;
    double dz = tpar->dvzmax;

    // Level 1: Particles with previous links
    for (i = 0; i < orig_parts; i++) {
        P *curr_path_inf = &curr->path_info[i];
        if (curr_path_inf->prev < 0) continue;
        int prev_idx = curr_path_inf->prev;
        if (prev_idx < 0 || prev_idx >= prev->num_parts) continue;
        P *prev_path_inf = &prev->path_info[prev_idx];
        for (d = 0; d < 3; d++)
            predicted[d] = 2 * curr_path_inf->x[d] - prev_path_inf->x[d];
        int num_cands = find_candidates_in_3d(next, predicted, dx, dy, dz, cand_indices, get_track_candidates());
        for (k = 0; k < num_cands; k++) {
            float acc = 0.0;
            for (d = 0; d < 3; d++) {
                float diff = curr_path_inf->x[d] - 2 * next->path_info[cand_indices[k]].x[d] + prev_path_inf->x[d];
                acc += diff * diff;
            }
            decis[k] = sqrtf(acc);
            linkdecis[k] = cand_indices[k];
        }
        if (num_cands > 1) {
            sort(num_cands, decis, linkdecis);
        }
        if (num_cands > 0 && next->path_info[linkdecis[0]].prev < 0) {
            curr_path_inf->next = linkdecis[0];
            next->path_info[linkdecis[0]].prev = i;
            count1++;
        } else {
            curr_path_inf->next = -1;
        }
    }

    // Level 2: No previous link, but neighbors have previous links
    for (i = 0; i < orig_parts; i++) {
        P *curr_path_inf = &curr->path_info[i];
        if (curr_path_inf->prev >= 0 || curr_path_inf->next >= 0) continue;
        nvel = 0;
        for (d = 0; d < 3; d++) vel[d] = 0.0;
        for (int j = 0; j < orig_parts; j++) {
            if (j == i) continue;
            P *nbr = &curr->path_info[j];
            if (fabs(nbr->x[0] - curr_path_inf->x[0]) < dx &&
                fabs(nbr->x[1] - curr_path_inf->x[1]) < dy &&
                fabs(nbr->x[2] - curr_path_inf->x[2]) < dz &&
                nbr->prev >= 0) {
                for (d = 0; d < 3; d++)
                    vel[d] += nbr->x[d] - prev->path_info[nbr->prev].x[d];
                nvel++;
            }
        }
        if (nvel == 0) continue;
        for (d = 0; d < 3; d++) vel[d] /= nvel;
        for (d = 0; d < 3; d++)
            predicted[d] = curr_path_inf->x[d] + vel[d];
        int num_cands = find_candidates_in_3d(next, predicted, dx, dy, dz, cand_indices, get_track_candidates());
        for (k = 0; k < num_cands; k++) {
            float acc = 0.0;
            for (d = 0; d < 3; d++) {
                float diff = curr_path_inf->x[d] - 2 * next->path_info[cand_indices[k]].x[d] + predicted[d];
                acc += diff * diff;
            }
            decis[k] = sqrtf(acc);
            linkdecis[k] = cand_indices[k];
        }
        if (num_cands > 1) {
            sort(num_cands, decis, linkdecis);
        }
        if (num_cands > 0 && next->path_info[linkdecis[0]].prev < 0) {
            curr_path_inf->next = linkdecis[0];
            next->path_info[linkdecis[0]].prev = i;
            count1++;
        } else {
            curr_path_inf->next = -1;
        }
    }

    // Level 3: No previous link, no neighbors with previous links
    for (i = 0; i < orig_parts; i++) {
        P *curr_path_inf = &curr->path_info[i];
        if (curr_path_inf->prev >= 0 || curr_path_inf->next >= 0) continue;
        for (d = 0; d < 3; d++)
            predicted[d] = curr_path_inf->x[d];
        int num_cands = find_candidates_in_3d(next, predicted, dx, dy, dz, cand_indices, get_track_candidates());
        for (k = 0; k < num_cands; k++) {
            float acc = 0.0;
            for (d = 0; d < 3; d++) {
                float diff = curr_path_inf->x[d] - 2 * next->path_info[cand_indices[k]].x[d] + predicted[d];
                acc += diff * diff;
            }
            decis[k] = sqrtf(acc);
            linkdecis[k] = cand_indices[k];
        }
        if (num_cands > 1) {
            sort(num_cands, decis, linkdecis);
        }
        if (num_cands > 0 && next->path_info[linkdecis[0]].prev < 0) {
            curr_path_inf->next = linkdecis[0];
            next->path_info[linkdecis[0]].prev = i;
            count1++;
        } else {
            curr_path_inf->next = -1;
        }
    }
    return count1;
}

static double uniform(double a, double b) { return a + (b - a) * (rand() / (RAND_MAX + 1.0)); }

/* Random frames, some particles in clusters, at the same places, or without a
   position, the previous links partly set. */
static void random_frame(frame *f, int num, double size, int nprev) {
    int i;
    frame_init(f, 1, num > 0 ? num : 1);
    f->num_parts = (rand() % 10 == 0) ? -1 : num;
    for (i = 0; i < num; i++) {
        P *p = &f->path_info[i];
        int kind = rand() % 20;
        if (kind == 0 && i > 0) *p = f->path_info[rand() % i];       /* the same */
        else if (kind == 1) { p->x[0] = NAN; p->x[1] = 0; p->x[2] = 0; }
        else if (kind < 6) {                                            /* a cluster */
            p->x[0] = uniform(0, 0.3); p->x[1] = uniform(0, 0.3); p->x[2] = uniform(0, 0.3);
        } else {
            p->x[0] = uniform(-size, size); p->x[1] = uniform(-size, size); 
            p->x[2] = uniform(-size/3, size/3);
        }
        p->prev = (nprev > 0 && rand() % 3) ? rand() % nprev : -1;
        p->next = -2;
    }
}

/* The search grid finds what looking at all particles finds: same links. */
START_TEST(test_link_frames_unchanged)
{
    int trial, i, links, ref_links, n[3];
    frame f[3], g[3];
    track_par tpar;
    double boxes[] = {0.05, 0.4, 1.5, 6., 0., -1., INFINITY, NAN};
    
    srand(7);
    for (trial = 0; trial < 4000; trial++) {
        for (i = 0; i < 3; i++) n[i] = rand() % (trial % 50 == 0 ? 3000 : 300);
        random_frame(&f[0], n[0], 5., 0);
        random_frame(&f[1], n[1], 5., f[0].num_parts);
        random_frame(&f[2], n[2], 5., 0);
        for (i = 0; i < 3; i++) {
            frame_init(&g[i], 1, n[i] > 0 ? n[i] : 1);
            g[i].num_parts = f[i].num_parts;
            if (n[i] > 0) memcpy(g[i].path_info, f[i].path_info, n[i] * sizeof(P));
        }
        tpar.dvxmax = boxes[rand() % 4];
        tpar.dvymax = (rand() % 6) ? tpar.dvxmax : boxes[rand() % 8];
        tpar.dvzmax = (rand() % 6) ? tpar.dvxmax : boxes[rand() % 8];
        set_track_candidates(1 + rand() % ((rand() % 4) ? 6 : 64));
        
        ref_links = reference_link_frames(&f[0], &f[1], &f[2], &tpar);
        links = track3d_link_frames(&g[0], &g[1], &g[2], &tpar);
        
        fail_unless(links == ref_links, "trial %d: %d links in place of %d", 
            trial, links, ref_links);
        for (i = 0; i < n[1]; i++) 
            fail_unless(g[1].path_info[i].next == f[1].path_info[i].next, 
                "trial %d: particle %d", trial, i);
        for (i = 0; i < n[2]; i++) 
            fail_unless(g[2].path_info[i].prev == f[2].path_info[i].prev, 
                "trial %d: particle %d of next", trial, i);
        for (i = 0; i < 3; i++) { free_frame(&f[i]); free_frame(&g[i]); }
    }
    set_track_candidates(MAX_CANDS);
}
END_TEST

/* Previous links to particles that the previous frame doesn't have are ignored,
   also those of neighbours. They used to be read out of bounds. */
START_TEST(test_link_frames_bad_prev)
{
    frame f[3];
    track_par tpar = {0};
    int i;
    
    for (i = 0; i < 3; i++) {
        frame_init(&f[i], 1, 4);
        f[i].num_parts = 2;
    }
    for (i = 0; i < 2; i++) {
        vec_set(f[0].path_info[i].x, i, 0, 0);
        vec_set(f[1].path_info[i].x, i + 0.1, 0, 0);
        vec_set(f[2].path_info[i].x, i + 0.2, 0, 0);
        f[1].path_info[i].next = f[2].path_info[i].prev = -2;
    }
    f[1].path_info[0].prev = 1000;  /* neither exists */
    f[1].path_info[1].prev = -1;
    tpar.dvxmax = tpar.dvymax = tpar.dvzmax = 5;
    
    fail_unless(track3d_link_frames(&f[0], &f[1], &f[2], &tpar) >= 0);
    fail_unless(f[1].path_info[1].next >= 0);
    for (i = 0; i < 3; i++) free_frame(&f[i]);
}
END_TEST

/* Many particles far apart along one direction: boxes of the size of the search 
   box would be too many there, so they are made larger. Before, the rest of the
   particles were all put into the last box, and searched one by one. */
START_TEST(test_link_frames_long_scene)
{
    enum { N = 400000 };
    frame f[3];
    track_par tpar = {0};
    int i, k;
    clock_t start;
    double seconds;
    
    for (k = 0; k < 3; k++) {
        frame_init(&f[k], 1, N);
        f[k].num_parts = N;
        for (i = 0; i < N; i++) {
            vec_set(f[k].path_info[i].x, i + 0.01*k, 0, 0);
            f[k].path_info[i].prev = -1;
            f[k].path_info[i].next = -2;
        }
    }
    tpar.dvxmax = tpar.dvymax = tpar.dvzmax = 0.1;
    
    start = clock();
    fail_unless(track3d_link_frames(&f[0], &f[1], &f[2], &tpar) == N);
    seconds = (double) (clock() - start) / CLOCKS_PER_SEC;
    fail_unless(seconds < 20, "%.1f s", seconds);   /* 0.1 s; over 120 before */
    for (i = 0; i < N; i++) fail_unless(f[1].path_info[i].next == i);
    for (k = 0; k < 3; k++) free_frame(&f[k]);
}
END_TEST

/* Running out of memory is reported, and the budget is given back. */
START_TEST(test_link_frames_memory)
{
    frame f[3];
    track_par tpar = {0};
    size_t before;
    int i;
    
    srand(8);
    for (i = 0; i < 3; i++) random_frame(&f[i], 2000, 5., i ? 2000 : 0);
    tpar.dvxmax = tpar.dvymax = tpar.dvzmax = 0.4;
    before = optv_mem_reserved();
    optv_set_memory_limit(before + 1000);
    fail_unless(track3d_link_frames(&f[0], &f[1], &f[2], &tpar) == -1);
    fail_unless(optv_error_is_memory());
    optv_set_memory_limit(0);
    fail_unless(optv_mem_reserved() == before);
    fail_unless(track3d_link_frames(&f[0], &f[1], &f[2], &tpar) >= 0);
    fail_unless(optv_mem_reserved() == before);
    for (i = 0; i < 3; i++) free_frame(&f[i]);
}
END_TEST

Suite *track3d_suite(void)
{
    Suite *s;
    TCase *tc_core;

    s = suite_create("Track3D");

    /* Core test case */
    tc_core = tcase_create("core test");
    tcase_add_test(tc_core, test_track3d_no_add);
    tcase_add_test(tc_core, test_candidates_in_3d_nearest);
    tcase_add_test(tc_core, test_link_frames_unchanged);
    tcase_add_test(tc_core, test_link_frames_memory);
    tcase_add_test(tc_core, test_link_frames_bad_prev);
    tcase_add_test(tc_core, test_link_frames_long_scene);
    tcase_set_timeout(tc_core, 300);
    suite_add_tcase(s, tc_core);

    tc_core = tcase_create("test_cavity");
    tcase_add_test(tc_core, track3d_test_cavity);
    suite_add_tcase(s, tc_core);

    tc_core = tcase_create("burgers test");
    tcase_add_test(tc_core, track3d_test_burgers);
    suite_add_tcase(s, tc_core);

    return s;
}

int main(void)
{
    int number_failed;
    Suite *s;
    SRunner *sr;

    s = track3d_suite();
    sr = srunner_create(s);

    // srunner_set_fork_status(sr, CK_NOFORK);

    srunner_run_all(sr, CK_VERBOSE);
    number_failed = srunner_ntests_failed(sr);
    srunner_free(sr);

    return (number_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
