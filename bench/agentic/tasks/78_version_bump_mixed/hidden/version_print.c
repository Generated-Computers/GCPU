#include <stdio.h>
#include "meshtool_version.h"
int main(void)
{
    printf("%s %d %d %d %d\n", MESHTOOL_VERSION, MESHTOOL_VERSION_MAJOR, MESHTOOL_VERSION_MINOR,
           MESHTOOL_VERSION_PATCH, MESHTOOL_VERSION_NUM);
    return 0;
}
