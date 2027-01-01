#ifndef DOLPHIN_GXDISPLIST_H
#define DOLPHIN_GXDISPLIST_H

#include <dolphin/types.h>

#ifdef __cplusplus
extern "C" {
#endif

void GXBeginDisplayList(void* list, u32 size);
u32 GXEndDisplayList(void);
void GXCallDisplayList(const void* list, u32 nbytes);
/* Aurora (port patch): the hardware's call command for a list in main memory, read when the decoder gets
 * there; lists elsewhere are copied in as by GXCallDisplayList. */
void GXCallDisplayListAt(const void* list, u32 nbytes);

#ifdef __cplusplus
}
#endif

#endif
