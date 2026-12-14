// ncc_main_glue.c - minimal standalone C entry glue for compiling any standard C program
// directly to a native nvptx64 GPU .cubin (zero rvvm RISC-V emulation).
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern int main(int argc, char **argv);

// Stub so gcpu_rt.bc links cleanly for non-Python native C programs.
int Py_AddPendingCall(int (*func)(void *), void *arg) {
    (void)func; (void)arg;
    return 0;
}

int gcpu_main_init(void) {
    return 0;
}

int gcpu_main_call(void) {
    static char req[65536];
    static char *argv[128];
    int fd = open("/dev/gcpu_req", O_RDONLY);
    int argc = 1;
    argv[0] = (char *)"prog";
    if (fd >= 0) {
        ssize_t n = read(fd, req, sizeof(req) - 1);
        close(fd);
        if (n > 0) {
            req[n] = '\0';
            // Protocol: cwd \0 argc_str \0 argv[0] \0 argv[1] ... \0 env...
            char *p = req;
            char *end = req + n;
            const char *cwd = p;
            p += strlen(p) + 1;
            if (cwd[0]) chdir(cwd);
            if (p < end) {
                int want = atoi(p);
                p += strlen(p) + 1;
                argc = 0;
                while (p < end && argc < want && argc < 127) {
                    argv[argc++] = p;
                    p += strlen(p) + 1;
                }
            }
            if (argc == 0) { argv[0] = (char *)"prog"; argc = 1; }
        }
    }
    argv[argc] = NULL;
    int rc = main(argc, argv);
    fflush(stdout);
    fflush(stderr);
    return rc;
}
