using System;
using System.Runtime.InteropServices;

// What Metal says this process has allocated on the GPU: MTLDevice.currentAllocatedSize, in bytes.
// "The current size, in bytes, of all resources allocated by this device": textures, buffers and render targets of
// the whole process, Unity's own included (its back buffers, its editor windows). So a number is only useful as a
// difference: read it, load something, read it again.
// Read through the Objective-C runtime, so the project needs no native plugin. macOS only; -1 elsewhere.
public static class GpuMemory
{
#if UNITY_STANDALONE_OSX || UNITY_EDITOR_OSX
    [DllImport("/System/Library/Frameworks/Metal.framework/Metal")]
    static extern IntPtr MTLCreateSystemDefaultDevice();
    [DllImport("/usr/lib/libobjc.A.dylib")]
    static extern IntPtr sel_registerName(string name);
    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    static extern ulong Send(IntPtr receiver, IntPtr selector);

    static IntPtr device, selector;

    public static long Allocated()
    {
        if (device == IntPtr.Zero)
        {
            device = MTLCreateSystemDefaultDevice();       // the system has one GPU; Metal hands out the same device object
            selector = sel_registerName("currentAllocatedSize");
        }
        return device == IntPtr.Zero ? -1 : (long)Send(device, selector);
    }
#else
    public static long Allocated() { return -1; }
#endif
}
