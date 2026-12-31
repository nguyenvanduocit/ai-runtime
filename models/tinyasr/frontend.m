#import <Accelerate/Accelerate.h>
#import <CommonCrypto/CommonDigest.h>
#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

// Keep one provider and its arrays per recognizer. Rust serializes access.
@interface ZapFrontend : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLMultiArray *mel, *mask;
@property(nonatomic, strong) MLDictionaryFeatureProvider *input;
@property(nonatomic, strong) MLPredictionOptions *options;
@end
@implementation ZapFrontend
@end

enum { Tile = 64, Rows = Tile + 6, Mel = 2 * Rows + 7, Dim = 256, Bins = 80 };

// Says on stderr where the networks run.
int zap_verbose;

static BOOL checkPlan(NSURL *url, MLModelConfiguration *cfg, BOOL ane) API_AVAILABLE(macos(14.4)) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block int matched = 0, count = 0;
    [MLComputePlan loadContentsOfURL:url configuration:cfg
                   completionHandler:^(MLComputePlan *plan, NSError *error) {
        if (error) NSLog(@"Core ML plan: %@", error);
        Class wanted = ane ? MLNeuralEngineComputeDevice.class : MLGPUComputeDevice.class;
        for (MLModelStructureProgramOperation *op in plan.modelStructure.program.functions[@"main"].block.operations) {
            if (![op.operatorName.pathExtension isEqual:@"conv"] && ![op.operatorName isEqual:@"conv"])
                continue;
            count++;
            id device = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
            if ([device isKindOfClass:wanted]) matched++;
        }
        dispatch_semaphore_signal(done);
    }];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC))) return NO;
    if (zap_verbose)
        fprintf(stderr, "Core ML plan: %s preferred for %d/%d Zapformer convolutions\n",
                ane ? "ANE" : "Metal GPU", matched, count);
    return matched > 0;
}

static BOOL matchesWeights(MLModel *model, NSURL *file) {
    NSString *expected = model.modelDescription.metadata[MLModelCreatorDefinedKey][@"vi_sha256"];
    NSData *data = [NSData dataWithContentsOfURL:file options:NSDataReadingMappedIfSafe error:nil];
    if (!data || data.length > UINT32_MAX || expected.length != 64) return NO;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, (CC_LONG)data.length, digest);
    NSMutableString *actual = [NSMutableString string];
    for (unsigned i = 0; i < sizeof digest; i++) [actual appendFormat:@"%02x", digest[i]];
    return [actual isEqual:expected];
}

void *zap_open(const char *directory, int ane) {
    @autoreleasepool {
        if (@available(macOS 14.4, *)) {
            NSURL *dir = [NSURL fileURLWithFileSystemRepresentation:directory isDirectory:YES relativeToURL:nil];
            NSURL *url = [dir URLByAppendingPathComponent:@"zap-v1.mlmodelc"];
            MLModelConfiguration *cfg = [MLModelConfiguration new];
            cfg.computeUnits = ane ? MLComputeUnitsCPUAndNeuralEngine : MLComputeUnitsCPUAndGPU;
            if (!ane) {
                cfg.preferredMetalDevice = MTLCreateSystemDefaultDevice();
                if (!cfg.preferredMetalDevice) return NULL;
            }
            ZapFrontend *ctx = [ZapFrontend new];
            NSError *err = nil;
            ctx.model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!ctx.model) {
                NSLog(@"Core ML: %@", err);
                return NULL;
            }
            if (!matchesWeights(ctx.model, [dir URLByAppendingPathComponent:@"vi.tzf"])) {
                fprintf(stderr, "Core ML frontend does not match vi.tzf\n");
                return NULL;
            }
            if (!checkPlan(url, cfg, ane)) return NULL;
            ctx.mel = [[MLMultiArray alloc] initWithShape:@[@1,@1,@(Mel),@(Bins)]
                                                 dataType:MLMultiArrayDataTypeFloat32 error:&err];
            ctx.mask = [[MLMultiArray alloc] initWithShape:@[@1,@1,@(Rows),@1]
                                                  dataType:MLMultiArrayDataTypeFloat32 error:&err];
            MLMultiArray *out = [[MLMultiArray alloc] initWithShape:@[@1,@(Dim),@1,@(Tile)]
                                                           dataType:MLMultiArrayDataTypeFloat32 error:&err];
            if (!ctx.mel || !ctx.mask || !out) return NULL;
            ctx.input = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"mel":ctx.mel, @"mask":ctx.mask}
                                                                         error:&err];
            if (!ctx.input) return NULL;
            ctx.options = [MLPredictionOptions new];
            ctx.options.outputBackings = @{@"embedding":out};
            return (__bridge_retained void *)ctx;
        }
        return NULL;
    }
}

void zap_close(void *handle) {
    @autoreleasepool { (void)CFBridgingRelease(handle); }
}

// 'first' and 'valid' refer to embedding rows including the halo.
// The slice of mel starts at the first valid row, with no physical padding.
int zap_tile(void *handle, const float *mel, size_t first, size_t valid, float *dst, size_t n) {
    @autoreleasepool {
        if (@available(macOS 14.4, *)) {
            if (first > 3 || valid > Rows - first || n > Tile || first + valid < 3 + n) return 0;
            ZapFrontend *ctx = (__bridge ZapFrontend *)handle;
            __block BOOL ready = NO;
            [ctx.mel getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *s) {
                if (s[3].intValue != 1 || s[2].intValue != Bins || size < Mel * Bins * sizeof(float)) return;
                size_t start = 2 * first * Bins, len = (2 * valid + 7) * Bins;
                float *p = bytes;
                memset(p, 0, start * sizeof(float));
                memcpy(p + start, mel, len * sizeof(float));
                memset(p + start + len, 0, (Mel * Bins - start - len) * sizeof(float));
                ready = YES;
            }];
            if (!ready) return 0;
            [ctx.mask getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *s) {
                size_t stride = s[2].unsignedIntegerValue;
                for (size_t i = 0; i < Rows; i++)
                    ((float *)bytes)[i * stride] = i >= first && i < first + valid;
            }];
            NSError *err = nil;
            id<MLFeatureProvider> result = [ctx.model predictionFromFeatures:ctx.input options:ctx.options error:&err];
            MLMultiArray *out = [result featureValueForName:@"embedding"].multiArrayValue;
            if (out.dataType != MLMultiArrayDataTypeFloat32 || ![out.shape isEqual:@[@1,@(Dim),@1,@(Tile)]]) {
                NSLog(@"Core ML prediction: %@", err);
                return 0;
            }
            [out getBytesWithHandler:^(const void *bytes, NSInteger size) {
                const float *p = bytes;
                size_t channel = out.strides[1].unsignedIntegerValue;
                size_t time = out.strides[3].unsignedIntegerValue;
                if (channel == Tile && time == 1 && n == Tile) {
                    vDSP_mtrans(p, 1, dst, 1, Tile, Dim);
                } else {
                    for (size_t i = 0; i < n; i++)
                        for (size_t j = 0; j < Dim; j++)
                            dst[i * Dim + j] = p[i * time + j * channel];
                }
            }];
            return 1;
        }
        return 0;
    }
}
