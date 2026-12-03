// The state of the phone that can spoil a timing run, for the records of ManyDemoPhone.cs.
#import <Foundation/Foundation.h>
#import <CallKit/CallKit.h>

extern "C" {

// 0 nominal, 1 fair, 2 serious, 3 critical (NSProcessInfoThermalState).
int GreybrickThermalState()
{
    return (int)[[NSProcessInfo processInfo] thermalState];
}

int GreybrickLowPowerMode()
{
    return [[NSProcessInfo processInfo] isLowPowerModeEnabled] ? 1 : 0;
}

// The arguments the app was started with, one per line. The caller frees the string.
char* GreybrickArguments()
{
    NSString *joined = [[[NSProcessInfo processInfo] arguments] componentsJoinedByString:@"\n"];
    return strdup([joined UTF8String]);
}

// Phone and video calls that have not ended, as CallKit shows them to this app.
int GreybrickActiveCalls()
{
    static CXCallObserver *observer = nil;
    if (observer == nil) observer = [[CXCallObserver alloc] init];
    int active = 0;
    for (CXCall *call in observer.calls)
        if (!call.hasEnded) active++;
    return active;
}

}
