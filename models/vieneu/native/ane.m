#import <CoreML/CoreML.h>
#import <Accelerate/Accelerate.h>

// Only the final MOSS stage has 192 independent time steps per six frames.
// Keep decoding on Accelerate for the initial, shorter audio block.
static MLModel *models[4];
static MLMultiArray *features;
static MLDictionaryFeatureProvider *feed;

static NSURL *pathFor(NSURL *folder, int i, NSString *ext) {
    return [folder URLByAppendingPathComponent:[NSString stringWithFormat:@"ane/%d.%@", 41 + 4 * i, ext]];
}
static BOOL reportPlan(NSURL *url, MLModelConfiguration *cfg) {
    if (@available(macOS 14.4, *)) {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block BOOL ok = YES;
        [MLComputePlan loadContentsOfURL:url
                           configuration:cfg
                       completionHandler:^(MLComputePlan *p, NSError *e) {
                         NSArray *layers = p.modelStructure.neuralNetwork.layers;
                         if (!layers.count)
                             ok = NO;
                         for (MLModelStructureNeuralNetworkLayer *l in layers) {
                             id device = [p computeDeviceUsageForNeuralNetworkLayer:l].preferredComputeDevice;
                             fprintf(stderr, "%s: %s\n", l.name.UTF8String,
                                     NSStringFromClass([device class]).UTF8String);
                             if (![device isKindOfClass:MLNeuralEngineComputeDevice.class])
                                 ok = NO;
                         }
                         dispatch_semaphore_signal(sem);
                       }];
        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC)))
            return NO;
        return ok;
    }
    return NO;
}
// vn_ff does nothing without `feed`, which only a complete load sets.
void vn_ane_clear(void) {
    feed = nil;
    features = nil;
    for (int i = 0; i < 4; i++)
        models[i] = nil;
}
int vn_ane(const char *folder, int compile) {
    @autoreleasepool {
        vn_ane_clear();
        NSURL *dir = [NSURL fileURLWithFileSystemRepresentation:folder isDirectory:YES relativeToURL:nil];
        NSError *error = nil;
        MLModelConfiguration *cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        for (int i = 0; i < 4; i++) {
            NSURL *url = pathFor(dir, i, @"mlmodelc");
            if (compile) {
                NSURL *tmp = [MLModel compileModelAtURL:pathFor(dir, i, @"mlmodel") error:&error];
                if (!tmp) {
                    NSLog(@"Core ML compile failed: %@", error);
                    return 0;
                }
                BOOL preferred = reportPlan(tmp, cfg);
                NSFileManager *fm = [NSFileManager defaultManager];
                if ([fm fileExistsAtPath:url.path]) {
                    if (![fm replaceItemAtURL:url
                                withItemAtURL:tmp
                               backupItemName:nil
                                      options:0
                             resultingItemURL:NULL
                                        error:&error]) {
                        NSLog(@"%@", error);
                        return 0;
                    }
                } else if (![fm moveItemAtURL:tmp toURL:url error:&error]) {
                    NSLog(@"%@", error);
                    return 0;
                }
                if (!preferred)
                    fprintf(stderr, "Core ML did not confirm ANE for all layers\n");
            }
            if (![[NSFileManager defaultManager] fileExistsAtPath:url.path])
                return 0;
            models[i] = [MLModel modelWithContentsOfURL:url configuration:cfg error:&error];
            if (!models[i]) {
                NSLog(@"%@", error);
                return 0;
            }
        }
        features = [[MLMultiArray alloc] initWithShape:@[ @1, @256, @1, @192 ]
                                              dataType:MLMultiArrayDataTypeFloat32
                                                 error:&error];
        if (!features)
            return 0;
        feed = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : features} error:&error];
        return feed != nil;
    }
}
int vn_ff(int layer, const float *x, float *y) {
    if (layer < 0 || layer >= 4 || !feed || !models[layer])
        return 0;
    @autoreleasepool {
        NSError *error = nil;
        vDSP_mtrans(x, 1, features.dataPointer, 1, 256, 192);
        id<MLFeatureProvider> pred = [models[layer] predictionFromFeatures:feed error:&error];
        MLMultiArray *a = [pred featureValueForName:@"y"].multiArrayValue;
        if (!a || a.dataType != MLMultiArrayDataTypeFloat32 || a.count != 256 * 192 ||
            a.strides[1].intValue != 192 || a.strides[3].intValue != 1)
            return 0;
        vDSP_mtrans(a.dataPointer, 1, y, 1, 192, 256);
        return 1;
    }
}
