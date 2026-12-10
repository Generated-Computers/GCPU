#include <stdio.h>
#include "meshtool_version.h"

/* prints the version of the native extension; built by the release pipeline as a sanity check */
int main(void)
{
    printf("meshtool-native %s (%d)\n", MESHTOOL_VERSION, MESHTOOL_VERSION_NUM);
    return 0;
}
