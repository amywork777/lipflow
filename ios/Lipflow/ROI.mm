#import <opencv2/core.hpp>
#import <opencv2/imgproc.hpp>
#import <opencv2/calib3d.hpp>
#import "ROI.h"
@implementation ROI
+ (NSData *)gray:(CVPixelBufferRef)b {
    CVPixelBufferLockBaseAddress(b, kCVPixelBufferLock_ReadOnly);
    cv::Mat bgra((int)CVPixelBufferGetHeight(b), (int)CVPixelBufferGetWidth(b), CV_8UC4, CVPixelBufferGetBaseAddress(b), CVPixelBufferGetBytesPerRow(b)), gray;
    cv::cvtColor(bgra, gray, cv::COLOR_BGRA2GRAY);
    NSData *data = [NSData dataWithBytes:gray.data length:gray.total()];
    CVPixelBufferUnlockBaseAddress(b, kCVPixelBufferLock_ReadOnly);
    return data;
}
+ (NSData *)crops:(NSArray<NSData *> *)frames width:(int)w height:(int)h anchors:(NSArray<NSArray<NSNumber *> *> *)anchors reference:(NSArray<NSNumber *> *)reference {
    int n = (int)frames.count;
    if (!n || anchors.count != n || reference.count != 8) return nil;
    std::vector<cv::Mat> lm(n); std::vector<int> valid;
    cv::Mat ref(4,2,CV_32F);
    for (int j=0;j<8;j++) ref.ptr<float>()[j] = reference[j].floatValue;
    for(int i=0;i<n;i++) {
        if (frames[i].length != w*h) return nil;
        if(anchors[i].count==8) {
            lm[i]=cv::Mat(4,2,CV_32F);
            for(int j=0;j<8;j++) lm[i].ptr<float>()[j]=anchors[i][j].floatValue;
            valid.push_back(i);
        }
    }
    if(valid.empty()) return nil;
    for(int i=0;i<valid.front();i++) lm[i]=lm[valid.front()].clone();
    for(int i=valid.back()+1;i<n;i++) lm[i]=lm[valid.back()].clone();
    for(size_t v=1;v<valid.size();v++) {
        int a=valid[v-1],b=valid[v];
        for(int i=a+1;i<b;i++) lm[i]=lm[a]+(lm[b]-lm[a])*((float)(i-a)/(b-a));
    }
    NSMutableData *out=[NSMutableData dataWithLength:n*96*96];
    for(int i=0;i<n;i++) {
        int m=std::min({6,i,n-1-i});
        cv::Mat sm=cv::Mat::zeros(4,2,CV_32F);
        for(int j=i-m;j<=i+m;j++) sm+=lm[j];
        sm/=(2*m+1);
        cv::Mat delta; cv::reduce(lm[i]-sm,delta,0,cv::REDUCE_AVG);
        for(int j=0;j<4;j++) sm.row(j)+=delta;
        cv::Mat tf=cv::estimateAffinePartial2D(sm,ref,cv::noArray(),cv::LMEDS);
        if(tf.empty()) tf=cv::estimateAffinePartial2D(lm[i],ref);
        if(tf.empty()) return nil;
        double x=sm.at<float>(3,0),y=sm.at<float>(3,1);
        int cx=(int)std::nearbyint(std::clamp(tf.at<double>(0,0)*x+tf.at<double>(0,1)*y+tf.at<double>(0,2),48.,208.));
        int cy=(int)std::nearbyint(std::clamp(tf.at<double>(1,0)*x+tf.at<double>(1,1)*y+tf.at<double>(1,2),48.,208.));
        cv::Mat gray(h,w,CV_8UC1,(void *)frames[i].bytes),warped;
        cv::warpAffine(gray,warped,tf,cv::Size(256,256),cv::INTER_LINEAR,cv::BORDER_CONSTANT,0);
        cv::Mat dest(96,96,CV_8UC1,(uint8_t *)out.mutableBytes+i*96*96);
        warped(cv::Rect(cx-48,cy-48,96,96)).copyTo(dest);
    }
    return out;
}
@end
