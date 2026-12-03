#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
NS_ASSUME_NONNULL_BEGIN
@interface ROI : NSObject
+ (NSData *)gray:(CVPixelBufferRef)buffer;
+ (nullable NSData *)crops:(NSArray<NSData *> *)frames width:(int)width height:(int)height anchors:(NSArray<NSArray<NSNumber *> *> *)anchors reference:(NSArray<NSNumber *> *)reference;
@end
NS_ASSUME_NONNULL_END
