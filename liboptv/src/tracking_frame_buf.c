/*
Implementation for the tracking frame buffers. Each frame holds target information
for all cameras, correspondence information and path links information.

Contains functions for dealing with the frame content, such as comparing and
reading targets, correspondences, etc.
*/

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include "tracking_frame_buf.h"
#include "optv_mem.h"

/* Check that target t1 is equal to target t2, i.e. all their fields are equal.
 * 
 * Arguments:
 * target *t1, *t2 - the target structures to compare.
 * 
 * Returns:
 * true if all fields are equal, false otherwise.
*/
int compare_targets(target *t1, target *t2) {
    return (\
        (t1->pnr == t2->pnr) && (t1->x == t2->x) && (t1->y == t2->y) && \
        (t1->n == t2->n) && (t1->nx == t2->nx) && (t1->ny == t2->ny) && \
        (t1->sumg == t2->sumg) && (t1->tnr == t2->tnr));
}

/* target_file_name() builds the name of a targets file. */
static void target_file_name(char *out, char *file_base, int frame_num) {
    if (frame_num > 0) {
        snprintf(out, STR_MAX_LEN + 1, "%s%04d%s", file_base, frame_num,
            "_targets");
    } else {
        snprintf(out, STR_MAX_LEN + 1, "%s%s", file_base, "_targets");
    }
}

/* count_targets() reads only the header of a targets file, to find out how
 * many targets it holds, so that a big enough buffer can be allocated before
 * calling read_targets().
 *
 * Returns:
 * the number of targets declared in the file, or -1 if an error occurred.
 */
int count_targets(char *file_base, int frame_num) {
    FILE *filein;
    int num_targets;
    char filename[STR_MAX_LEN + 1];

    target_file_name(filename, file_base, frame_num);
    filein = fopen(filename, "r");
    if (!filein) return -1;

    if (fscanf(filein, "%d", &num_targets) != 1 || num_targets < 0)
        num_targets = -1;
    fclose(filein);
    return num_targets;
}

/* How many records of at least min_chars each can be in the rest of a file. */
#define MIN_TARGET_CHARS 15 /* 8 numbers of a digit, separated */
#define MIN_PATH_CHARS 15
static int room_for(FILE *file, int min_chars) {
    long here = ftell(file), end;
    
    if (here < 0 || fseek(file, 0, SEEK_END) != 0) return INT_MAX;
    end = ftell(file);
    if (end < 0 || fseek(file, here, SEEK_SET) != 0) return INT_MAX;
    return (end - here) / min_chars < INT_MAX - 1 ? 
        (int) ((end - here) / min_chars) + 1 : INT_MAX;
}

/* read_targets(), see below, into one of three places: a buffer of room for
   max_targets, camera `cam` of the frame `self`, made room in, or an array that it
   allocates and returns in *alloc. Unused ones are NULL. */
static int read_targets_into(target buffer[], int max_targets, frame *self, 
    int cam, target **alloc, char* file_base, int frame_num) 
{
    FILE *FILEIN;
    int	tix, num_targets, scanf_ok;
    char filein[STR_MAX_LEN + 1];

    target_file_name(filein, file_base, frame_num);
    
    FILEIN = fopen (filein, "r");
    if (! FILEIN) {
        printf("Can't open ascii file: %s\n", filein);
        goto handle_error;
    }

    if (fscanf(FILEIN, "%d\n", &num_targets) != 1 || num_targets < 0) {
        optv_set_error("Bad format for targets file: %s", filein);
        printf("%s\n", optv_last_error());
        goto handle_error;
    }
    /* Make room, unless the file can't hold as many as it says. */
    if (self != NULL || alloc != NULL) {
        if ((self == NULL || num_targets > self->max_targets) && 
            num_targets > room_for(FILEIN, MIN_TARGET_CHARS)) 
        {
            optv_set_error("Bad format for targets file: %s. It is too short "
                "for %d targets.", filein, num_targets);
            printf("%s\n", optv_last_error());
            goto handle_error;
        }
        if (self != NULL) {
            if (!frame_ensure_capacity(self, num_targets)) goto handle_error;
            buffer = self->targets[cam];
        } else {
            if (!optv_mem_check((size_t) num_targets * sizeof(target),
                    "the targets array", "Reduce the number of targets in the "
                    "file.")) goto handle_error;
            *alloc = buffer = (target *) malloc(
                (num_targets > 0 ? num_targets : 1) * sizeof(target));
            if (buffer == NULL) {
                optv_set_memory_error("Out of memory reading %d targets from "
                    "%s.", num_targets, filein);
                goto handle_error;
            }
        }
    } else if (num_targets > max_targets) {
        optv_set_error("The targets file %s holds %d targets, there is room for "
            "%d.", filein, num_targets, max_targets);
        printf("%s\n", optv_last_error());
        goto handle_error;
    }
    
    for (tix = 0; tix < num_targets; tix++)	{
	  scanf_ok = fscanf (FILEIN, "%d %lf %lf %d %d %d %d %d\n",
		  &(buffer[tix].pnr),  &(buffer[tix].x),
		  &(buffer[tix].y),    &(buffer[tix].n),
		  &(buffer[tix].nx),   &(buffer[tix].ny),
		  &(buffer[tix].sumg), &(buffer[tix].tnr) );
      
      if (scanf_ok != 8) {
        optv_set_error("Bad format for targets file: %s. It should have %d "
            "targets, number %d can't be read.", filein, num_targets, tix + 1);
        printf("%s\n", optv_last_error());
        goto handle_error;
      }
	}
    
    fclose (FILEIN);
	return num_targets;

handle_error:
    if (FILEIN != NULL) fclose (FILEIN);
    if (alloc != NULL) {
        free(*alloc);
        *alloc = NULL;
    }
    return -1;
}

/* Reads targets from a file. The number of targets is read from the first
 * line, then each line is one target.
 * 
 * Arguments:
 * target buffer[] - an allocated array of target structs to fill in from
 *   files.
 * char* file_base - base name of the files to read, to which a frame number
 *   and the suffix '_targets' is added.
 * int frame_num - number of frame to add to file_base. A value of 0 or less
 *   means that no frame number should be added.
 * 
 * Returns:
 * the number of targets found in the file, or -1 if an error occurred.
*/

int read_targets(target buffer[], char* file_base, int frame_num) {
    return read_targets_into(buffer, INT_MAX, NULL, 0, NULL, file_base, 
        frame_num);
}

/* read_targets_n() is read_targets() into a buffer with room for max_targets. If
   the file holds more, nothing is written beyond and it returns -1, with
   optv_last_error() saying so. */
int read_targets_n(target buffer[], int max_targets, char* file_base, 
    int frame_num) 
{
    return read_targets_into(buffer, max_targets, NULL, 0, NULL, file_base, 
        frame_num);
}

/* read_targets_alloc() is read_targets() into an array that it allocates, of
   the size that the file says, checked against the memory budget and the size of
   the file. The caller frees *targets. On failure it returns -1 and sets 
   *targets to NULL. */
int read_targets_alloc(char* file_base, int frame_num, target **targets) {
    *targets = NULL;
    return read_targets_into(NULL, 0, NULL, 0, targets, file_base, frame_num);
}

/* Writes targets to a file. The number of targets is written to the first
 * line, then each line is one target.
 * 
 * Arguments:
 * target buffer[] - an allocated array of target structs to fill in from
 *   files.
 * int num_targets - length of the targets buffer.
 * char* file_base - base name of the files to read, to which a frame number
 *   and the suffix '_targets' is added.
 * int frame_num - number of frame to add to file_base. A value of 0 or less
 *   means that no frame number should be added.
 * 
 * Returns:
 * True value on success, or 0 if an error occurred.
*/
int write_targets(target buffer[], int num_targets, char* file_base, \
    int frame_num) {
    
    FILE *FILEOUT;
    int	tix, printf_ok, success = 0;
    char fileout[STR_MAX_LEN + 1];
    
    if (frame_num == 0){
        tix = snprintf(fileout, sizeof(fileout), "%s%s", file_base, "_targets");
    } else {
        tix = snprintf(fileout, sizeof(fileout), "%s%04d%s", file_base, 
            frame_num, "_targets");
    }
    if (tix < 0 || tix >= (int) sizeof(fileout)) {
        printf("File name too long: %s\n", file_base);
        return 0;
    }

    FILEOUT = fopen(fileout, "w");
    if (! FILEOUT) {
        printf("Can't open ascii file: %s\n", fileout);
        goto finalize;
    }
    
    if (fprintf (FILEOUT, "%d\n", num_targets) <= 0) {
        printf("Write error in file %s\n", fileout);
        goto finalize;
    }
    
    for (tix = 0; tix < num_targets; tix++)	{
	    printf_ok = fprintf(FILEOUT, "%4d %9.4f %9.4f %5d %5d %5d %5d %5d\n",
		    buffer[tix].pnr, buffer[tix].x,
		    buffer[tix].y, buffer[tix].n,
		    buffer[tix].nx, buffer[tix].ny,
		    buffer[tix].sumg, buffer[tix].tnr);
        if (printf_ok <= 0) {
            printf("Write error in file %s\n", fileout);
            goto finalize;
        }
	}
    success = 1;

finalize:
    if (FILEOUT != NULL) fclose (FILEOUT);
    return success;
}

/* Check that two correspondence structs are equal, i.e. all their fields are 
 * equal.
 * 
 * Arguments:
 * corres *c1, *c2 - the target structures to compare.
 * 
 * Returns:
 * true if all fields are equal, false otherwise.
*/
int compare_corres(corres *c1, corres *c2) {
    return ((c1->nr == c2->nr) && (c1->p[0] == c2->p[0]) && \
        (c1->p[1] == c2->p[1]) && (c1->p[2] == c2->p[2]) && \
        (c1->p[3] == c2->p[3]));
}

/* Check that two path info (P) structs are equal, i.e. all their fields are 
 * equal.
 * 
 * Arguments:
 * P *p1, *p2 - the target structures to compare.
 * 
 * Returns:
 * true if all fields are equal, false otherwise.
*/
int compare_path_info(P *p1, P *p2) {
    int iter;
    if (!((p1->prev == p2->prev) && (p1->next == p2->next) && \
        (p1->prio == p2->prio) && (p1->finaldecis == p2->finaldecis) && \
        (p1->inlist == p2->inlist) && vec_cmp(p1->x, p2->x)))
        return 0;

    for (iter = 0; iter < POSI; iter++) {
        if (p1->decis[iter] != p2->decis[iter]) return 0;
        if (p1->linkdecis[iter] != p2->linkdecis[iter]) return 0;
    }
    return 1;
}

/* register_link_candidate() adds information on a possible link to a path info
 * structure.
 *
 * Arguments:
 * P *self - the path info structure to modify.
 * fitness_t fitness - the likelihood of the link candidate to actually be the
 *     correct link, based on physical criteria.
 * int cand - the candidate's index in next frame's target list.
 */
void register_link_candidate(P *self, fitness_t fitness, int cand) {
    int i, worst = 0;
    
    /* The list is full: keep the best POSI candidates (lower is better). */
    if (self->inlist >= POSI) {
        for (i = 1; i < POSI; i++)
            if (self->decis[i] > self->decis[worst]) worst = i;
        if (fitness < self->decis[worst]) {
            self->decis[worst] = fitness;
            self->linkdecis[worst] = cand;
        }
        return;
    }
    
    self->decis[self->inlist] = fitness;
    self->linkdecis[self->inlist] = cand;
    self->inlist++;
}

/* reset_links() sets the prev, next and prio integer pointers to the
 * default value representing no link.
 *
 * Arguments:
 * P *self - the path info structure to modify.
 */
void reset_links(P *self) {
    self->prev = PREV_NONE;
    self->next = NEXT_NONE;
    self->prio = PRIO_DEFAULT;
}

/* close_written() is fclose() that also fails if writing did. */
static int close_written(FILE *file) {
    int failed = ferror(file);
    return (fclose(file) != 0 || failed) ? -1 : 0;
}

/* numbered_name() makes the name of a frame's file, e.g. rt_is.10001 
 * 
 * Returns:
 * 1 on success, 0 if the name is too long.
 */
static int numbered_name(char out[STR_MAX_LEN + 1], char *base, int frame_num) {
    int len = snprintf(out, STR_MAX_LEN + 1, "%s.%d", base, frame_num);
    if (len >= 0 && len <= STR_MAX_LEN) return 1;
    optv_set_error("File name too long: %s", base);
    printf("File name too long: %s\n", base);
    return 0;
}

/* read_path_frame(), see below, that makes room for the particles in the frame 
   `self`, unless it's NULL. */
static int read_path_into(corres *cor_buf, P *path_buf, int max_parts, 
    frame *self,
    char *corres_file_base, char *linkage_file_base, char *prio_file_base,
    int frame_num)
{
    FILE *filein = NULL, *linkagein = NULL, *prioin = NULL;
    char fname[STR_MAX_LEN + 1];
    int read_res = 0, targets = -1, alt_link = 0, unused;
    int header = 0, num_known;
    double discard; /* For position values that are to be read again from a 
                       differnt file. */
    
    /* File format: first line contains the number of points, then each line is
    a record of path and correspondence info. We don't need the nuber of points
    because we read to EOF anyway. */
    
    if (!numbered_name(fname, corres_file_base, frame_num)) goto finalize;
    filein = fopen (fname, "r");
    if (!filein) {
        /* Keeping the printf until we have proper logging. */
        printf("Can't open ascii file: %s\n", fname);
        goto finalize;
    }
    
    read_res = fscanf(filein, "%d\n", &header);
    if (read_res == 0) {
        optv_set_error("Bad format for particles file: %s", fname);
        goto finalize;
    }
    if (read_res == EOF || feof(filein)) goto finalize; /* no particles */
    
    if (linkage_file_base != NULL) {
        if (!numbered_name(fname, linkage_file_base, frame_num)) goto finalize;
        linkagein = fopen (fname, "r");
        
        if (!linkagein) {
            /* Keeping the printf until we have proper logging. */
            optv_set_error("Can't open linkage file: %s", fname);
            printf("%s\n", optv_last_error());
            goto finalize;
        }
    
        if (fscanf(linkagein, "%d\n", &unused) != 1) {
            optv_set_error("Bad format for linkage file: %s", fname);
            goto finalize;
        }
    }
    
    if (prio_file_base != NULL) {
        if (!numbered_name(fname, prio_file_base, frame_num)) goto finalize;
        prioin = fopen (fname, "r");
        
        if (!prioin) {
            /* Keeping the printf until we have proper logging. */
            optv_set_error("Can't open prio file: %s", fname);
            printf("%s\n", optv_last_error());
            goto finalize;
        }
    
        if (fscanf(prioin, "%d\n", &unused) != 1) {
            optv_set_error("Bad format for prio file: %s", fname);
            goto finalize;
        }
    }
    
    /* Make room for as many as the file says, if it can hold them. */
    if (self != NULL) {
        num_known = header;
        if (header > self->max_targets) {
            num_known = room_for(filein, MIN_PATH_CHARS);
            if (header < num_known) num_known = header;
        }
        if (!frame_ensure_capacity(self, num_known)) goto finalize;
        cor_buf = self->correspond;
        path_buf = self->path_info;
    }
    
    targets = 0;
    do {
        if (self == NULL && targets >= max_parts) {
            optv_set_error("The particles file %s.%d holds more than %d "
                "particles, the room there is.", corres_file_base, frame_num,
                max_parts);
            printf("%s\n", optv_last_error());
            targets = -1;
            break;
        }
        
        /* There may be more. */
        if (self != NULL && targets >= self->max_targets) {
            if (!frame_ensure_capacity(self, targets + targets/2 + 1)) {
                optv_clear_error(); /* that was only a try */
                if (!frame_ensure_capacity(self, targets + 1)) {
                    targets = -1;
                    break;
                }
            }
            cor_buf = self->correspond + targets;
            path_buf = self->path_info + targets;
        }
        
        if (linkagein != NULL) {
            read_res = fscanf(linkagein, "%d %d %lf %lf %lf\n",
	            &(path_buf->prev), &(path_buf->next), &discard, &discard, &discard);
            if (read_res != 5) {
                optv_set_error("Error with linkage file format in: %s.%d, link "
                    "of particle %d.", linkage_file_base, frame_num, targets + 1);
                printf("%s\n", optv_last_error());
                targets = -1;
                break;
            }
        } else {
            /* Defaults: */
            path_buf->prev = -1;
            path_buf->next = -2;
        }
        
        if (prioin != NULL) {
            read_res = fscanf( prioin, "%d %d %lf %lf %lf %d\n",
                &unused, &unused, &discard, &discard, &discard,
                &(path_buf->prio) );
            if (read_res != 6) {
                optv_set_error("Error with prio file format in: %s.%d, link "
                    "of particle %d.", prio_file_base, frame_num, targets + 1);
                printf("%s\n", optv_last_error());
                targets = -1;
                break;
            }
        } else {
            path_buf->prio = 4;
        }
        
        /* Initialize tracking-related transient variables. These never get
        saved or restored. */
        path_buf->inlist = 0;
        path_buf->finaldecis = 1000000.0;
        
        for (alt_link = 0; alt_link < POSI; alt_link++) {
            path_buf->decis[alt_link] = 0.0;
            path_buf->linkdecis[alt_link] = -999;
        }
        
        /* Rest of values: */
        read_res = fscanf(filein, "%d %lf %lf %lf %d %d %d %d\n",\
            &unused, &(path_buf->x[0]), &(path_buf->x[1]), &(path_buf->x[2]),
            &(cor_buf->p[0]), &(cor_buf->p[1]), &(cor_buf->p[2]),
            &(cor_buf->p[3]) );
        
        if (read_res != 8) {
            optv_set_error("Bad format for particles file: %s.%d, particle %d "
                "can't be read.", corres_file_base, frame_num, targets + 1);
            printf("%s\n", optv_last_error());
            targets = -1;
            break;
        }
        
        cor_buf->nr = ++targets;
        
        cor_buf++;
        path_buf++;
    } while (!feof(filein));
    
finalize:
    if (filein != NULL) fclose(filein);
    if (linkagein != NULL) fclose(linkagein);
    if (prioin != NULL) fclose(prioin);
    return targets;
}

/* Reads rt_is files. these files contain both the path info and the 
 * information on correspondence between targets on the different images.
 * Sets fields not in file to default values.
 * 
 * Arguments:
 * corres *cor_buf - a buffer of corres structs to fill in from the file.
 * P *path_buf - same for path info structures.
 * char* corres_file_base, *linkage_file_base - base names of the output
 *   correspondence and likage files respectively, to which a frame number
 *   is added. Without separator.
 * char *prio_file_base - for the linkage file with added 'prio' column.
 * int frame_num - number of frame to add to file_base. A value of 0 or less
 *   means that no frame number should be added. The '.' separator is added
 * between the name and the frame number.
 * 
 * Returns:
 * The number of points read for this frame. -1 on failure, and if there are no
 * points or no file. In case of failure, optv_last_error() says what is wrong
 * with the file.
*/
int read_path_frame(corres *cor_buf, P *path_buf, \
    char *corres_file_base, char *linkage_file_base, char *prio_file_base,
    int frame_num)
{
    return read_path_into(cor_buf, path_buf, INT_MAX, NULL, corres_file_base, 
        linkage_file_base, prio_file_base, frame_num);
}

/* read_path_frame_n() is read_path_frame() into buffers with room for max_parts
   particles. If the file holds more, nothing is written beyond and it returns
   -1, with optv_last_error() saying so. */
int read_path_frame_n(corres *cor_buf, P *path_buf, int max_parts,
    char *corres_file_base, char *linkage_file_base, char *prio_file_base,
    int frame_num)
{
    return read_path_into(cor_buf, path_buf, max_parts, NULL, corres_file_base,
        linkage_file_base, prio_file_base, frame_num);
}

/* write_path_frame() writes the correspondence and linkage information for a
 * frame with the next and previous frames. The information is weirdly 
 * distributed among two files. The rt_is file holds correspondence and 
 * position data, and the ptv_is holds linkage data.
 *
 * Arguments:
 * corres *cor_buf - an array of corres structs to write to the files.
 * P *path_buf - same for path info structures.
 * int num_parts - number of particles represented by the cor_buf and path_buf
 *   arrays, i.e. the arrays' length.
 * char* corres_file_base, *linkage_file_base - base names of the output
 *   correspondence and likage files respectively, to which a frame number
 *   is added. Without separator.
 * char *prio_file_base - for the linkage file with added 'prio' column.
 * int frame_num - number of frame to add to file_base. The '.' separator is 
 * added between the name and the frame number.
 * 
 * Returns:
 * True on success. 0 on failure.
 */
int write_path_frame(corres *cor_buf, P *path_buf, int num_parts,\
    char *corres_file_base, char *linkage_file_base, char *prio_file_base,
    int frame_num) 
{
    FILE *corres_file, *linkage_file = NULL, *prio_file = NULL;
    char corres_fname[STR_MAX_LEN + 1], linkage_fname[STR_MAX_LEN + 1];
    char prio_fname[STR_MAX_LEN + 1];
    int	pix, success = 0;
    const char *bad_name = corres_fname;

    /* All names first, so that nothing is written if one is wrong. */
    if (!numbered_name(corres_fname, corres_file_base, frame_num) ||
        !numbered_name(linkage_fname, linkage_file_base, frame_num) ||
        (prio_file_base != NULL && 
            !numbered_name(prio_fname, prio_file_base, frame_num))) return 0;
    
    corres_file = fopen (corres_fname, "w");
    if (corres_file == NULL) {
        printf("Can't open file %s for writing\n", corres_fname);
        goto finalize;
    }
    
    linkage_file = fopen (linkage_fname, "w");
    if (linkage_file == NULL) {
        printf("Can't open file %s for writing\n", linkage_fname);
        bad_name = linkage_fname;
        goto finalize;
    }

    fprintf(corres_file, "%d\n", num_parts);
    fprintf(linkage_file, "%d\n", num_parts);
    
    if (prio_file_base != NULL) {
        prio_file = fopen (prio_fname, "w");
        if (prio_file == NULL) {
            printf("Can't open file %s for writing\n", prio_fname);
            bad_name = prio_fname;
            goto finalize;
        }
        fprintf(prio_file, "%d\n", num_parts);
    }

    for(pix = 0; pix < num_parts; pix++) {
        fprintf(linkage_file, "%4d %4d %10.3f %10.3f %10.3f\n",
	        path_buf[pix].prev, path_buf[pix].next, path_buf[pix].x[0],
	        path_buf[pix].x[1], path_buf[pix].x[2]);   
        
        fprintf(corres_file, "%4d %9.3f %9.3f %9.3f %4d %4d %4d %4d\n",
	        pix + 1, path_buf[pix].x[0], path_buf[pix].x[1], path_buf[pix].x[2],
    	    cor_buf[pix].p[0], cor_buf[pix].p[1], cor_buf[pix].p[2],
            cor_buf[pix].p[3]);
        
        if (prio_file_base == NULL) continue;
        fprintf(prio_file, "%4d %4d %10.3f %10.3f %10.3f %d\n",
            path_buf[pix].prev, path_buf[pix].next, path_buf[pix].x[0],
            path_buf[pix].x[1], path_buf[pix].x[2], path_buf[pix].prio);
    }
    success = 1;

finalize:
    /* A full disk may be found out about only when closing. */
    if (corres_file != NULL && close_written(corres_file) != 0) success = 0;
    if (linkage_file != NULL && close_written(linkage_file) != 0) {
        success = 0;
        bad_name = linkage_fname;
    }
    if (prio_file != NULL && close_written(prio_file) != 0) {
        success = 0;
        bad_name = prio_fname;
    }
    
    if (!success)
        optv_set_error("Can't write the results of frame %d to %s. Is there "
            "such a folder, are you allowed to write there, and is there room "
            "on the disk?", frame_num, bad_name);
    return success;
}

/* init_frame() initializes a frame object, allocates its arrays and sets up 
 * the frame data.
 *  
 * Arguments:
 * int num_cams - number of cameras per frame.
 * int max_targets - number of elements to allocate for the different buffers
 *     held by a frame.
 */
int frame_init(frame *new_frame, int num_cams, int max_targets) {
    int cam, ok;
    size_t bytes;
    
    memset(new_frame, 0, sizeof(frame));
    if (num_cams < 1 || num_cams > 4 || max_targets < 0) {
        optv_set_error("A frame can have 1 to 4 cameras and not %d.", num_cams);
        return 0;
    }
    if (max_targets == 0) max_targets = 1;
    bytes = (size_t) max_targets * 
        (num_cams * sizeof(target) + sizeof(P) + sizeof(corres));
    if (!optv_mem_reserve(bytes,
            "the frame buffers", "Reduce the number of targets per image, or "
            "the number of frames kept in the tracking buffer."))
        return 0;
    new_frame->reserved = bytes;
    
    new_frame->path_info = (P *) calloc(max_targets, sizeof(P));
    new_frame->correspond = (corres *) calloc(max_targets, sizeof(corres));
    
    new_frame->targets = (target**) calloc(num_cams, sizeof(target*));
    new_frame->num_targets = (int *) calloc(num_cams, sizeof(int));
    
    ok = (new_frame->path_info != NULL && new_frame->correspond != NULL &&
        new_frame->targets != NULL && new_frame->num_targets != NULL);
    for (cam = 0; cam < num_cams && ok; cam++) {
        new_frame->num_cams = cam + 1;
        new_frame->targets[cam] = \
            (target *) calloc(max_targets, sizeof(target));
        ok = (new_frame->targets[cam] != NULL);
    }
    if (!ok) {
        free_frame(new_frame);
        optv_set_memory_error("Out of memory allocating frame buffers for %d targets. "
            "Reduce the number of targets per image.", max_targets);
        return 0;
    }
    
    new_frame->max_targets = max_targets;
    new_frame->num_parts = 0;
    return 1;
}

/* frame_ensure_capacity() grows the per-frame buffers (targets of each
 * camera, path info and correspondences) so that each can hold at least
 * min_targets elements. Existing data is preserved; new space is zeroed.
 * Never shrinks.
 *
 * Returns:
 * 1 on success, 0 if memory could not be allocated (frame left valid, with
 * its previous capacity).
 */
int frame_ensure_capacity(frame *self, int min_targets) {
    int cam, old = self->max_targets;
    size_t more;
    void *tmp;

    if (min_targets <= old) return 1;

    more = (size_t) (min_targets - old) * 
        (self->num_cams * sizeof(target) + sizeof(P) + sizeof(corres));
    if (!optv_mem_reserve(more, "the frame buffers", 
            "Reduce the number of targets per image, or the number of "
            "frames kept in the tracking buffer.")) 
        return 0;

    for (cam = 0; cam < self->num_cams; cam++) {
        tmp = realloc(self->targets[cam], min_targets * sizeof(target));
        if (tmp == NULL) goto nomem;
        self->targets[cam] = (target *) tmp;
        memset(self->targets[cam] + old, 0, (min_targets - old) * sizeof(target));
    }

    tmp = realloc(self->path_info, min_targets * sizeof(P));
    if (tmp == NULL) goto nomem;
    self->path_info = (P *) tmp;
    memset(self->path_info + old, 0, (min_targets - old) * sizeof(P));

    tmp = realloc(self->correspond, min_targets * sizeof(corres));
    if (tmp == NULL) goto nomem;
    self->correspond = (corres *) tmp;
    memset(self->correspond + old, 0, (min_targets - old) * sizeof(corres));

    self->max_targets = min_targets;
    self->reserved += more;
    return 1;

nomem:
    optv_mem_release(more);
    optv_set_memory_error("Out of memory growing the frame buffers to %d targets. "
        "Reduce the number of targets per image.", min_targets);
    return 0;
}

/* free_frame() frees all memory allocated for the frame arrays.
 * 
 * Arguments:
 * frame *self - the frame to free.
 */
void free_frame(frame *self) {
    free(self->path_info);
    self->path_info = NULL;
    
    free(self->correspond);
    self->correspond = NULL;
    
    free(self->num_targets);
    self->num_targets = NULL;
    
    for (; self->num_cams > 0; self->num_cams--) {
        free(self->targets[self->num_cams - 1]);
        self->targets[self->num_cams - 1] = NULL;
    }
    
    free(self->targets);
    self->targets = NULL;
    
    optv_mem_release(self->reserved);
    self->reserved = 0;
}

/* drop_dangling_numbers() makes sure that the particle numbers (tnr) of the
 * targets, which the tracker uses as array indices, are of particles that 
 * exist. Others are replaced by the value for "none", and reported by a 
 * warning. They come e.g. from particles deleted from the correspondences file
 * only.
 */
static void drop_dangling_numbers(frame *self, int frame_num) {
    int cam, i, *num, dropped = 0;
    
    for (cam = 0; cam < self->num_cams; cam++) {
        for (i = 0; i < self->num_targets[cam]; i++) {
            num = &(self->targets[cam][i].tnr);
            if (*num < 0 || *num >= self->num_parts) {
                if (*num != CORRES_NONE) dropped++;
                *num = CORRES_NONE;
            }
        }
            }
    
    if (dropped > 0) {
        optv_set_warning("Frame %d: %d targets refer to particles that don't "
            "exist, and are taken as unmatched. The targets files and the "
            "correspondences file don't match.", frame_num, dropped);
        printf("%s\n", optv_last_warning());
    }
}

/* read_frame() reads all of the frame associated data: correspondences,
 * targets, and whatever else is needed. Mark files to be ignored by passing 
 * NULL as name (only the path-info and prio files).
 * 
 * Arguments:
 * frame *self - the frame object to fill with the data read.
 * char* corres_file_base, *linkage_file_base - base names of the output
 *   correspondence and likage files respectively, to which a frame number
 *   is added. Without separator.
 * char *prio_file_base - for the linkage file with added 'prio' column.
 * char **target_file_base - an array of strings following the same rules as
 *   for file_base; one for each camera in the frame.
 * int frame_num - number of frame to add to file_base. A value of 0 or less
 *   means that no frame number should be added. The '.' separator is added
 *   between the name and the frame number.
 *
 * Returns:
 * True on success, false otherwise. Also false if there are no particles or a
 * file is missing. Then optv_last_error() is empty, and what there is was read.
 */
int read_frame(frame *self, char *corres_file_base, char *linkage_file_base,
    char *prio_file_base, char **target_file_base,
    int frame_num)
{
    int cam, ok = 1;
    
    /* Prevent crashes by testing for initial allocation */
    if (self->num_targets == NULL) return 0;
    self->num_parts = 0;
    for (cam = 0; cam < self->num_cams; cam++) self->num_targets[cam] = 0;
    optv_clear_error();
    
    /* The buffers grow if the files hold more. */
    self->num_parts = read_path_into(self->correspond, self->path_info, 0, self,
        corres_file_base, linkage_file_base, prio_file_base, frame_num);
    if (optv_error_is_memory()) return 0;
    if (self->num_parts == -1) ok = 0;
    
    /* Targets are read even if there are no particles. Otherwise those of the
       frame read before into this one stay, are taken for this frame's, and in
       the end written over its targets. */
    for (cam = 0; cam < self->num_cams; cam++) {
        self->num_targets[cam] = read_targets_into(NULL, 0, self, cam, NULL,
            target_file_base[cam], frame_num);
        if (self->num_targets[cam] == -1) {
            self->num_targets[cam] = 0;
            ok = 0;
        }
    }
    
    drop_dangling_numbers(self, frame_num);
    return ok;
}

/* write_frame() writes all of the frame associated data: correspondnces,
 * targets, path info, and whatever else is needed.
 * 
 * Arguments:
 * frame *self - the frame whose data is to be written.
 * char *corres_file_base - base name of the correspondence file to read, to 
 *   which a frame number is added. Without separator.
 * char *linkage_file_base - same as corres_file_base, for the linkage file.
 * char *prio_file_base - for the linkage file with added 'prio' column.
 * char **target_file_base - an array of strings following the same rules as
 *   for file_base; one for each camera in the frame.
 * int frame_num - number of frame to add to file_base. A value of 0 or less
 *   means that no frame number should be added. The '.' separator is added
 *   between the name and the frame number.
 *
 * Returns:
 * True on success, false otherwise. In case of failure, the state of output 
 * files is undefined.
 */
int write_frame(frame *self, char *corres_file_base, char *linkage_file_base,
    char *prio_file_base, char **target_file_base, int frame_num)
{
    int cam, status;
    
    status = write_path_frame(self->correspond, self->path_info,
        self->num_parts, corres_file_base, linkage_file_base, prio_file_base,
        frame_num);
    if (status == 0) return 0;
    
    for (cam = 0; cam < self->num_cams; cam++) {
        status = write_targets(
            self->targets[cam], self->num_targets[cam], target_file_base[cam],
            frame_num);
        if (status == 0) {
            optv_set_warning("The targets of frame %d, camera %d can't be "
                "written to %s.", frame_num, cam + 1, target_file_base[cam]);
            return 0;
        }
    }
    
    return 1;
}

// ----- Virtual functions redirection

void fb_free(framebuf_base *self) {
    self->_vptr->free(self);
}

int fb_read_frame_at_end(framebuf_base *self, int frame_num, int read_links) {
    return self->_vptr->read_frame_at_end(self, frame_num, read_links);
}

/* fb_load_frame_at_end() is fb_read_frame_at_end() for tracking, where a frame
 * that is missing or has no particles is normal, but one that doesn't fit in
 * memory or can't be read is not: the buffer then doesn't hold the data that 
 * was asked for, and would be written over it.
 *
 * Returns:
 * 0 in these cases (optv_last_error() has the details), otherwise 1.
 */
int fb_load_frame_at_end(framebuf_base *self, int frame_num, int read_links) {
    optv_clear_error();
    if (fb_read_frame_at_end(self, frame_num, read_links)) return 1;
    return optv_last_error()[0] == '\0';
}

/* fb_save_frame_from_start() is fb_write_frame_from_start() for tracking, where
 * the particles and links must be written. The targets may not be possible to
 * write, e.g. with the images in a read-only folder.
 *
 * Returns:
 * 0 if the particles and links were not written (optv_last_error() has the 
 * details), otherwise 1.
 */
int fb_save_frame_from_start(framebuf_base *self, int frame_num) {
    optv_clear_error();
    if (fb_write_frame_from_start(self, frame_num)) return 1;
    return optv_last_error()[0] == '\0';
}

int fb_write_frame_from_start(framebuf_base *self, int frame_num) {
    return self->_vptr->write_frame_from_start(self, frame_num);
}

int fb_base_init(framebuf_base *new_buf, int buf_len, int num_cams, int max_targets) {
    frame *alloc_frame;
    int ok = 1;

    new_buf->buf_len = buf_len;
    new_buf->num_cams = num_cams;

    new_buf->_ring_vec = (frame **) calloc(buf_len*2, sizeof(frame *));
    new_buf->_vptr = (fb_vtable*) malloc(sizeof(fb_vtable));
    if (new_buf->_ring_vec == NULL || new_buf->_vptr == NULL) {
        free(new_buf->_ring_vec);
        free(new_buf->_vptr);
        new_buf->_ring_vec = NULL;
        new_buf->_vptr = NULL;
        optv_set_memory_error("Out of memory allocating the frame buffers.");
        return 0;
    }
    new_buf->buf = new_buf->_ring_vec + buf_len;
    
    while (new_buf->buf != new_buf->_ring_vec) {
        new_buf->buf--;
        
        alloc_frame = (frame *) malloc(sizeof(frame));
        if (alloc_frame == NULL) 
            optv_set_memory_error("Out of memory allocating the frame buffers.");
        ok = (alloc_frame != NULL && 
            frame_init(alloc_frame, num_cams, max_targets));
        if (!ok) {
            free(alloc_frame);
            for (new_buf->buf++; new_buf->buf < new_buf->_ring_vec + buf_len; 
                new_buf->buf++)
            {
                free_frame(*(new_buf->buf));
                free(*(new_buf->buf));
            }
            free(new_buf->_ring_vec);
            free(new_buf->_vptr);
            new_buf->_ring_vec = new_buf->buf = NULL;
            new_buf->_vptr = NULL;
            return 0;
        }
        
        /* The second half of _ring_vec points to the same objects as the
           first half. This allows direct indexing like fb->buf[buf_len - 1]
           even when fb->buf moves forward. */
        *(new_buf->buf) = alloc_frame;
        *(new_buf->buf + buf_len) = alloc_frame;
    }
    /* Leaves new_buf->buf pointing to the beginning of _ring_vec,
    which is what we want. */
    return 1;
}

void fb_base_free(framebuf_base *self) {
    self->buf = self->_ring_vec;
    
    while (self->buf != self->_ring_vec + self->buf_len) {
        free_frame(*(self->buf));
        free(*(self->buf));
        self->buf++;
    }
    self->buf = NULL;
    
    free(self->_ring_vec);
    self->_ring_vec = NULL;
    
    free(self->_vptr);
    self->_vptr = NULL;
}

// -------- Specific Implementations of virtual functions.

/* fb_init() allocates a frame buffer object and creates the frames
 * it buffers. The buffer is a ring-buffer based on a double-size vector.
 *  
 * Arguments:
 * int buf_len - number of frames in the buffer.
 * int num_cams - number of cameras per frame.
 * int max_targets - number of elements to allocate for the different buffers
 *     held by a frame.
 * char *rt_file_base
 * 
 * Returns:
 * a pointer to the new dynamically allocated frame-buffer structure.
 */

int fb_init(framebuf *new_buf, int buf_len, int num_cams, int max_targets,\
    char *corres_file_base, char *linkage_file_base, char *prio_file_base,
    char **target_file_base)
{
    if (!fb_base_init(&new_buf->base, buf_len, num_cams, max_targets)) return 0;
    
    // Subclass-specific parameters:
    new_buf->corres_file_base = corres_file_base;
    new_buf->linkage_file_base = linkage_file_base;
    new_buf->prio_file_base = prio_file_base;
    new_buf->target_file_base = target_file_base;
    
    // Set up the virtual functions table:
    new_buf->base._vptr->free = fb_disk_free;
    new_buf->base._vptr->read_frame_at_end = fb_disk_read_frame_at_end;
    new_buf->base._vptr->write_frame_from_start = fb_disk_write_frame_from_start;
    return 1;
}

/* fb_free() frees all memory allocated for the frames and ring vector in a
 * framebuf object.
 * 
 * Arguments:
 * framebuf *self - the framebuf holding the memory to free.
 */
void fb_disk_free(framebuf_base *self_base) {
    fb_base_free(self_base);
}

/* fb_next() advances the start pointer of the frame buffer, resetting it to the
 * beginning after exceeding the buffer length.
 *
 * Arguments:
 * framebuf *self - the framebuf to advance.
 */
void fb_next(framebuf_base *self) {
    self->buf++;
    if (self->buf - self->_ring_vec >= self->buf_len)
        self->buf = self->_ring_vec;
}

/* fb_prev() backs the start pointer of the frame buffer, setting it to the
 * end after exceeding the buffer start.
 *
 * Arguments:
 * framebuf *self - the framebuf to advance.
 */
void fb_prev(framebuf_base *self) {
    self->buf--;
    if (self->buf < self->_ring_vec)
        self->buf = self->_ring_vec + self->buf_len - 1;
}

/* fb_read_frame_at_end() reads a frame to the last position in the ring.
 *
 * Arguments:
 * framebuf *self - the framebuf object doing the reading.
 * int frame_num - number of the frame to read in the sequence of frames.
 * int read_links - whether or not to read data in the linkage/prio files.
 *
 * Returns:
 * True on success, false on failure.
 */
int fb_disk_read_frame_at_end(framebuf_base *self_base, int frame_num, int read_links) {
    framebuf* self = (framebuf*)self_base;
    
    if (read_links) {
        return read_frame(self->base.buf[self->base.buf_len - 1], self->corres_file_base,
            self->linkage_file_base, self->prio_file_base, 
            self->target_file_base, frame_num);
    } else {
        return read_frame(self->base.buf[self->base.buf_len - 1], self->corres_file_base,
            NULL, NULL, self->target_file_base, frame_num);
    }
}

/* fb_write_frame_from_start() writes the frame to the first position in the ring.
 *
 * Arguments:
 * *self - the framebuf object doing the reading.
 * int frame_num - number of the frame to write in the sequence of frames.
 *
 * Returns:
 * True on success, false on failure.
 */
int fb_disk_write_frame_from_start(framebuf_base *self_base, int frame_num) {
    framebuf* self = (framebuf*)self_base;
    
    return write_frame(self->base.buf[0], self->corres_file_base,
        self->linkage_file_base, self->prio_file_base, self->target_file_base,
        frame_num);
}

