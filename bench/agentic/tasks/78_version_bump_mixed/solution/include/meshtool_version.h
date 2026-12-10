/* Version of the meshtool native extension. Keep in sync with setup.cfg. */
#ifndef MESHTOOL_VERSION_H
#define MESHTOOL_VERSION_H

#define MESHTOOL_VERSION "1.9.0"
#define MESHTOOL_VERSION_MAJOR 1
#define MESHTOOL_VERSION_MINOR 9
#define MESHTOOL_VERSION_PATCH 0

/* single number for #if checks, e.g. 2.3.4 -> 20304 */
#define MESHTOOL_VERSION_NUM \
    (MESHTOOL_VERSION_MAJOR * 10000 + MESHTOOL_VERSION_MINOR * 100 + MESHTOOL_VERSION_PATCH)

#endif
