// P35: runs the Vulkan compute decoder of codec A (shader/vk_decode.comp) and times it on the GPU.
//
// What is timed is the work that RTXNTC's own tool times with `ntc-cli --vk --benchmark N` (tools/cli/GraphicsPasses.cpp,
// DecompressTextureSetWithGraphicsAPI): one compute pass per mip level, each pass writes every texel of that level
// into textures, and two GPU timestamps (bottom of pipe, as NVRHI's timer query writes them) stand before the first
// pass and after the last one. Latents and weights are in GPU memory before the first timestamp.
//
// Build:  c++ -O2 -std=c++17 shader/vk_bench.cpp -o out/vk_bench -lvulkan
//         (macOS with Homebrew's vulkan-loader and molten-vk: add -I/opt/homebrew/include -L/opt/homebrew/lib)
// Run:    out/vk_bench DATA_FOLDER SPV_FOLDER half|float SIZE LEVELS FRAMES OUT_FILE
//   DATA_FOLDER  of scripts/v2_shader_bench.py export: near/far.f16|f32, latents<n>_first.r16, latents<n>_rest.r32
//   SPV_FOLDER   level_<k>.spv for k < LEVELS, compiled by experiments/p35_vulkan_decode.py for this file and precision
//   SIZE         side of level 0; LEVELS: how many levels one timed pass decodes (1 = level 0 only, 12 = the chain)
//   OUT_FILE     the decoded levels after the last pass: level 0 first, 8 bytes per texel
// Prints one JSON line: the median, the least and the largest time of FRAMES passes after 10 warm-up passes.
// Env VK_BENCH_DEVICE: index of the GPU (default: the first discrete GPU, or the first GPU).
//
// P36 (shader/vk_decode_fast.comp): two more arguments, WEIGHT_FILE and LAYOUT_FILE. Without them nothing changes.
//   out/vk_bench DATA_FOLDER SPV_FOLDER half|float SIZE LEVELS FRAMES OUT_FILE WEIGHT_FILE [LAYOUT_FILE]
//   WEIGHT_FILE  goes into the weight buffer in place of near/far (the 8-bit weights of mode 2, or the source of a layout)
//   LAYOUT_FILE  for cooperative vectors (VK_NV_cooperative_vector). Text lines, made by experiments/p36_fast_decode.py:
//                  M <id> <type> <rows> <cols> <offset> <layout>   a row-major matrix at <offset> of WEIGHT_FILE.
//                     <type>: 0 = 16-bit float, 3 = 8-bit integer, 1000491002 = 8-bit float E4M3 (VkComponentTypeKHR).
//                     <layout>: 0 = it stays row-major, each row at a multiple of 16 bytes; 2 = the driver's
//                     "inferencing optimal" layout, made here with vkConvertCooperativeVectorMatrixNV.
//                  B <id> <offset> <bytes>                         bytes that are copied (biases, scales)
//                The weight buffer is built from these, a matrix at a multiple of 64 bytes, a B block at a multiple of
//                16. The byte offset of each one is given to the shaders as the specialization constant <id>.
//   out/vk_bench caps    prints what the GPU says about cooperative vectors and integer dot products, and stops.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void chk(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "%s failed: VkResult %d\n", what, int(r)); exit(1); }
}

static std::vector<char> read_file(const std::string& path, bool must = true) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (must) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
        return {};
    }
    std::vector<char> d(size_t(f.tellg()));
    f.seekg(0);
    f.read(d.data(), std::streamsize(d.size()));
    return d;
}

static bool has_ext(const std::vector<VkExtensionProperties>& list, const char* name) {
    for (auto& e : list) if (!strcmp(e.extensionName, name)) return true;
    return false;
}

// VK_NV_cooperative_vector, declared here so that the file compiles with Vulkan headers that are older than the
// extension (the headers of Ubuntu 24.04). The functions come from the driver by name. With new headers, the
// static_asserts below compare these declarations with the real ones.
static const int GB_STYPE_COOPVEC_FEATURES = 1000491000, GB_STYPE_COOPVEC_PROPERTIES = 1000491002, GB_STYPE_COOPVEC_CONVERT = 1000491004;
struct GbCoopVecFeatures { VkStructureType sType; void* pNext; VkBool32 cooperativeVector; VkBool32 cooperativeVectorTraining; };
struct GbCoopVecProperties {
    VkStructureType sType; void* pNext;
    uint32_t inputType, inputInterpretation, matrixInterpretation, biasInterpretation, resultType;
    VkBool32 transpose;
};
union GbAddress { uint64_t deviceAddress; void* hostAddress; };
struct GbCoopVecConvert {
    VkStructureType sType; const void* pNext;
    size_t srcSize; GbAddress srcData; size_t* pDstSize; GbAddress dstData;
    uint32_t srcComponentType, dstComponentType, numRows, numColumns;
    uint32_t srcLayout; size_t srcStride; uint32_t dstLayout; size_t dstStride;
};
typedef VkResult (VKAPI_PTR *GbGetCoopVecProperties)(VkPhysicalDevice, uint32_t*, GbCoopVecProperties*);
typedef VkResult (VKAPI_PTR *GbConvertCoopVecMatrix)(VkDevice, const GbCoopVecConvert*);
typedef void (VKAPI_PTR *GbCmdConvertCoopVecMatrix)(VkCommandBuffer, uint32_t, const GbCoopVecConvert*);
#ifdef VK_NV_cooperative_vector
static_assert(sizeof(GbCoopVecFeatures) == sizeof(VkPhysicalDeviceCooperativeVectorFeaturesNV), "features");
static_assert(sizeof(GbCoopVecProperties) == sizeof(VkCooperativeVectorPropertiesNV), "properties");
static_assert(offsetof(GbCoopVecProperties, transpose) == offsetof(VkCooperativeVectorPropertiesNV, transpose), "properties");
static_assert(sizeof(GbCoopVecConvert) == sizeof(VkConvertCooperativeVectorMatrixInfoNV), "convert");
static_assert(offsetof(GbCoopVecConvert, pDstSize) == offsetof(VkConvertCooperativeVectorMatrixInfoNV, pDstSize), "convert");
static_assert(offsetof(GbCoopVecConvert, srcComponentType) == offsetof(VkConvertCooperativeVectorMatrixInfoNV, srcComponentType), "convert");
static_assert(offsetof(GbCoopVecConvert, srcStride) == offsetof(VkConvertCooperativeVectorMatrixInfoNV, srcStride), "convert");
static_assert(offsetof(GbCoopVecConvert, dstStride) == offsetof(VkConvertCooperativeVectorMatrixInfoNV, dstStride), "convert");
static_assert(GB_STYPE_COOPVEC_FEATURES == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV, "sType");
static_assert(GB_STYPE_COOPVEC_PROPERTIES == VK_STRUCTURE_TYPE_COOPERATIVE_VECTOR_PROPERTIES_NV, "sType");
static_assert(GB_STYPE_COOPVEC_CONVERT == VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV, "sType");
#endif
// VK_KHR_shader_integer_dot_product (core in Vulkan 1.3), declared for the same reason.
struct GbDotProductFeatures { VkStructureType sType; void* pNext; VkBool32 shaderIntegerDotProduct; };
static const int GB_STYPE_DOT_PRODUCT_FEATURES = 1000280000;
#ifdef VK_VERSION_1_3
static_assert(sizeof(GbDotProductFeatures) == sizeof(VkPhysicalDeviceShaderIntegerDotProductFeatures), "dot product");
static_assert(GB_STYPE_DOT_PRODUCT_FEATURES == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, "sType");
#endif

static size_t component_bytes(uint32_t type) {
    if (type == 0) return 2;                               // VK_COMPONENT_TYPE_FLOAT16_KHR
    if (type == 3 || type == 1000491002u) return 1;        // SINT8, FLOAT_E4M3
    fprintf(stderr, "layout file: component type %u is not known here\n", type);
    exit(1);
}

struct Gpu {
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool pool;
    VkPhysicalDeviceMemoryProperties mem;
};

static uint32_t memory_type(const Gpu& g, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < g.mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (g.mem.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type for flags %u\n", unsigned(want));
    exit(1);
}

struct Buffer { VkBuffer buf; VkDeviceMemory mem; VkDeviceSize size; };

static Buffer make_buffer(const Gpu& g, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool address = false) {
    Buffer b{};
    b.size = size;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage | (address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    chk(vkCreateBuffer(g.dev, &ci, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.dev, b.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(g, req.memoryTypeBits, props);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (address) ai.pNext = &flags;
    chk(vkAllocateMemory(g.dev, &ai, nullptr, &b.mem), "vkAllocateMemory");
    chk(vkBindBufferMemory(g.dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    return b;
}

static VkCommandBuffer begin_once(const Gpu& g) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = g.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    chk(vkAllocateCommandBuffers(g.dev, &ai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    chk(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    return cmd;
}

static void submit_wait(const Gpu& g, VkCommandBuffer cmd) {
    chk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    chk(vkQueueSubmit(g.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    chk(vkQueueWaitIdle(g.queue), "vkQueueWaitIdle");
}

// The data goes into GPU memory (device local), through a staging buffer, as an engine loads a texture.
static Buffer upload(const Gpu& g, const std::vector<char>& data, bool address = false) {
    VkDeviceSize size = std::max<size_t>(data.size(), 16);
    Buffer staging = make_buffer(g, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* p;
    chk(vkMapMemory(g.dev, staging.mem, 0, size, 0, &p), "vkMapMemory");
    memset(p, 0, size_t(size));
    memcpy(p, data.data(), data.size());
    vkUnmapMemory(g.dev, staging.mem);
    Buffer b = make_buffer(g, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, address);
    VkCommandBuffer cmd = begin_once(g);
    VkBufferCopy region{0, 0, size};
    vkCmdCopyBuffer(cmd, staging.buf, b.buf, 1, &region);
    submit_wait(g, cmd);
    vkDestroyBuffer(g.dev, staging.buf, nullptr);
    vkFreeMemory(g.dev, staging.mem, nullptr);
    return b;
}

struct Image { VkImage img; VkDeviceMemory mem; std::vector<VkImageView> views; };

static Image make_image(const Gpu& g, uint32_t size, uint32_t levels) {
    Image im{};
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {size, size, 1};
    ci.mipLevels = levels;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    chk(vkCreateImage(g.dev, &ci, nullptr, &im.img), "vkCreateImage");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g.dev, im.img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    chk(vkAllocateMemory(g.dev, &ai, nullptr, &im.mem), "vkAllocateMemory (image)");
    chk(vkBindImageMemory(g.dev, im.img, im.mem, 0), "vkBindImageMemory");
    for (uint32_t k = 0; k < levels; k++) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, k, 1, 0, 1};
        VkImageView v;
        chk(vkCreateImageView(g.dev, &vi, nullptr, &v), "vkCreateImageView");
        im.views.push_back(v);
    }
    return im;
}

int main(int argc, char** argv) {
    bool caps = argc == 2 && !strcmp(argv[1], "caps");
    if (argc < 8 && !caps) {
        fprintf(stderr, "usage: vk_bench DATA_FOLDER SPV_FOLDER half|float SIZE LEVELS FRAMES OUT_FILE [WEIGHT_FILE [LAYOUT_FILE]]\n"
                        "       vk_bench caps\n");
        return 1;
    }
    std::string data = caps ? "" : argv[1], spv = caps ? "" : argv[2], real = caps ? "float" : argv[3], out_file = caps ? "" : argv[7];
    std::string weight_file = argc > 8 ? argv[8] : "", layout_file = argc > 9 ? argv[9] : "";
    bool fast = caps || !weight_file.empty();                   // P36: a newer Vulkan and more features, if the GPU has them
    bool coop = !layout_file.empty();
    bool half = real == "half";
    uint32_t size = caps ? 0 : uint32_t(atoi(argv[4])), levels = caps ? 0 : uint32_t(atoi(argv[5]));
    int frames = caps ? 0 : atoi(argv[6]);
    const int warm = 10;

    // ---- instance and device -------------------------------------------------------------------------------------
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> iexts(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, iexts.data());
    std::vector<const char*> iext;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    if (has_ext(iexts, "VK_KHR_portability_enumeration")) {     // MoltenVK (the Mac, for the check only)
        iext.push_back("VK_KHR_portability_enumeration");
        ici.flags |= 0x00000001;                                 // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "greybrick vk_bench";
    app.apiVersion = fast ? VK_MAKE_API_VERSION(0, 1, 3, 0) : VK_API_VERSION_1_2;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = uint32_t(iext.size());
    ici.ppEnabledExtensionNames = iext.data();
    VkInstance inst;
    chk(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> physs(n);
    vkEnumeratePhysicalDevices(inst, &n, physs.data());
    if (physs.empty()) { fprintf(stderr, "no Vulkan device\n"); return 1; }
    int pick = -1;
    if (getenv("VK_BENCH_DEVICE")) pick = atoi(getenv("VK_BENCH_DEVICE"));
    for (size_t i = 0; pick < 0 && i < physs.size(); i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(physs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pick = int(i);
    }
    if (pick < 0) pick = 0;
    Gpu g{};
    g.phys = physs[size_t(pick)];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g.phys, &props);
    vkGetPhysicalDeviceMemoryProperties(g.phys, &g.mem);

    vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &n, qf.data());
    int family = -1;
    for (size_t i = 0; i < qf.size(); i++)
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0) { family = int(i); break; }
    if (family < 0) { fprintf(stderr, "no compute queue with timestamps\n"); return 1; }

    VkPhysicalDeviceVulkan12Features have12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features have11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    have11.pNext = &have12;
    VkPhysicalDeviceFeatures2 have{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    have.pNext = &have11;
    vkGetPhysicalDeviceFeatures2(g.phys, &have);
    if (!have11.storageBuffer16BitAccess) { fprintf(stderr, "the GPU has no 16-bit storage buffers\n"); return 1; }
    if (half && !have12.shaderFloat16) { fprintf(stderr, "the GPU has no 16-bit float arithmetic in shaders\n"); return 1; }

    vkEnumerateDeviceExtensionProperties(g.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> dexts(n);
    vkEnumerateDeviceExtensionProperties(g.phys, nullptr, &n, dexts.data());
    std::vector<const char*> dext;
    if (has_ext(dexts, "VK_KHR_portability_subset")) dext.push_back("VK_KHR_portability_subset");

    // P36: what the GPU has for the other ways of vk_decode_fast.comp. Nothing here is asked for without WEIGHT_FILE.
    bool api13 = props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0);
    bool has_coop = has_ext(dexts, "VK_NV_cooperative_vector");
    bool has_dot_ext = has_ext(dexts, "VK_KHR_shader_integer_dot_product");
    GbDotProductFeatures dot{VkStructureType(GB_STYPE_DOT_PRODUCT_FEATURES)};
    GbCoopVecFeatures cv{VkStructureType(GB_STYPE_COOPVEC_FEATURES)};
    if (fast) {
        VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if (api13 || has_dot_ext) { q.pNext = &dot; vkGetPhysicalDeviceFeatures2(g.phys, &q); dot.pNext = nullptr; }
        if (has_coop) { q.pNext = &cv; vkGetPhysicalDeviceFeatures2(g.phys, &q); cv.pNext = nullptr; }
    }
    if (caps) {
        printf("device: %s, Vulkan %u.%u.%u, driver %u\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
               VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), props.driverVersion);
        printf("16-bit float arithmetic: %d, Vulkan memory model: %d, integer dot product: %d\n", int(have12.shaderFloat16),
               int(have12.vulkanMemoryModel), int(dot.shaderIntegerDotProduct));
        printf("VK_NV_cooperative_vector: %d, VK_EXT_cooperative_vector: %d, feature cooperativeVector: %d\n", int(has_coop),
               int(has_ext(dexts, "VK_EXT_cooperative_vector")), int(cv.cooperativeVector));
        auto get = GbGetCoopVecProperties(vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeVectorPropertiesNV"));
        if (has_coop && get) {
            uint32_t count = 0;
            get(g.phys, &count, nullptr);
            std::vector<GbCoopVecProperties> list(count);
            for (auto& p : list) { p.sType = VkStructureType(GB_STYPE_COOPVEC_PROPERTIES); p.pNext = nullptr; }
            get(g.phys, &count, list.data());
            printf("cooperative vector combinations (input type, input read as, matrix, bias, result, transpose): %u\n", count);
            for (auto& p : list)
                printf("  %u %u %u %u %u %u\n", p.inputType, p.inputInterpretation, p.matrixInterpretation, p.biasInterpretation,
                       p.resultType, unsigned(p.transpose));
            printf("  (0 = 16-bit float, 1 = 32-bit float, 3 = 8-bit integer, 5 = 32-bit integer, 9 = 32-bit unsigned,\n"
                   "   1000491000 = packed 8-bit integers, 1000491002 = E4M3, 1000491003 = E5M2)\n");
        } else {
            printf("the list of cooperative vector combinations is not available\n");
        }
        return 0;
    }
    if (coop && !(has_coop && cv.cooperativeVector)) { fprintf(stderr, "the GPU has no cooperative vectors (VK_NV_cooperative_vector)\n"); return 1; }
    if (fast && !have12.shaderFloat16 && half) { fprintf(stderr, "the GPU has no 16-bit float arithmetic in shaders\n"); return 1; }

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = half ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;
    f11.pNext = &f12;
    if (fast) {
        f12.vulkanMemoryModel = coop ? have12.vulkanMemoryModel : VK_FALSE;
        f12.bufferDeviceAddress = coop ? have12.bufferDeviceAddress : VK_FALSE;       // for the conversion on the GPU
        void** tail = &f12.pNext;
        if (dot.shaderIntegerDotProduct) {
            if (!api13) dext.push_back("VK_KHR_shader_integer_dot_product");
            *tail = &dot;
            tail = &dot.pNext;
        }
        if (coop) {
            dext.push_back("VK_NV_cooperative_vector");
            cv.cooperativeVectorTraining = VK_FALSE;
            *tail = &cv;
            tail = &cv.pNext;
        }
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = uint32_t(family);
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(dext.size());
    dci.ppEnabledExtensionNames = dext.data();
    chk(vkCreateDevice(g.phys, &dci, nullptr, &g.dev), "vkCreateDevice");
    vkGetDeviceQueue(g.dev, uint32_t(family), 0, &g.queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = uint32_t(family);
    chk(vkCreateCommandPool(g.dev, &pci, nullptr, &g.pool), "vkCreateCommandPool");

    // ---- the file: weights (near, then far) and latents (layer 0, then layer 1), in GPU memory ---------------------
    std::string ext = half ? ".f16" : ".f32";
    std::vector<char> weights;
    uint32_t spec[48] = {0};                                    // P36: byte offsets in the weight buffer, for the shaders
    struct Pending { GbCoopVecConvert ci; size_t size, src_off, dst_off; };
    std::vector<Pending> pending;                               // matrices that the driver converts
    std::vector<char> cmd_src;
    bool use_cmd = false;
    if (!fast) {
        std::vector<char> far = read_file(data + "/far" + ext);
        weights = read_file(data + "/near" + ext);
        weights.insert(weights.end(), far.begin(), far.end());
    } else if (!coop) {
        weights = read_file(weight_file);
    } else {
        // Build the weight buffer from the layout file. A row-major matrix is copied row by row. For the driver's
        // layout, the driver gives the size, and the matrix is converted on the host (vkConvertCooperativeVectorMatrixNV)
        // or, if that call fails or VK_BENCH_CONVERT=cmd, on the GPU after the upload (vkCmdConvertCooperativeVectorMatrixNV).
        std::vector<char> src = read_file(weight_file);
        auto convert = GbConvertCoopVecMatrix(vkGetDeviceProcAddr(g.dev, "vkConvertCooperativeVectorMatrixNV"));
        use_cmd = getenv("VK_BENCH_CONVERT") && !strcmp(getenv("VK_BENCH_CONVERT"), "cmd");
        FILE* lf = fopen(layout_file.c_str(), "r");
        if (!lf) { fprintf(stderr, "cannot read %s\n", layout_file.c_str()); return 1; }
        char kind;
        while (fscanf(lf, " %c", &kind) == 1) {
            unsigned id = 0, type = 0, rows = 0, cols = 0, layout = 0;
            unsigned long long off = 0, bytes = 0;
            if (kind == 'B') {
                if (fscanf(lf, "%u %llu %llu", &id, &off, &bytes) != 3) { fprintf(stderr, "layout file: bad B line\n"); return 1; }
                weights.resize((weights.size() + 15) / 16 * 16, 0);
                if (id >= 48 || off + bytes > src.size()) { fprintf(stderr, "layout file: B %u is outside the file\n", id); return 1; }
                spec[id] = uint32_t(weights.size());
                weights.insert(weights.end(), src.begin() + long(off), src.begin() + long(off + bytes));
            } else if (kind == 'M') {
                if (fscanf(lf, "%u %u %u %u %llu %u", &id, &type, &rows, &cols, &off, &layout) != 6) { fprintf(stderr, "layout file: bad M line\n"); return 1; }
                size_t elem = component_bytes(type), row_bytes = size_t(cols) * elem;
                if (id >= 48 || off + rows * row_bytes > src.size()) { fprintf(stderr, "layout file: M %u is outside the file\n", id); return 1; }
                weights.resize((weights.size() + 63) / 64 * 64, 0);
                spec[id] = uint32_t(weights.size());
                if (layout == 0) {                              // row-major: each row at a multiple of 16 bytes
                    size_t stride = (row_bytes + 15) / 16 * 16;
                    for (unsigned r = 0; r < rows; r++) {
                        weights.insert(weights.end(), src.begin() + long(off + r * row_bytes), src.begin() + long(off + (r + 1) * row_bytes));
                        weights.resize(weights.size() + (stride - row_bytes), 0);
                    }
                } else {
                    if (!convert) { fprintf(stderr, "the driver has no vkConvertCooperativeVectorMatrixNV\n"); return 1; }
                    Pending pd{};
                    pd.ci.sType = VkStructureType(GB_STYPE_COOPVEC_CONVERT);
                    pd.ci.srcSize = rows * row_bytes;
                    pd.ci.srcComponentType = pd.ci.dstComponentType = type;
                    pd.ci.numRows = rows;
                    pd.ci.numColumns = cols;
                    pd.ci.srcLayout = 0;                        // VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV
                    pd.ci.srcStride = row_bytes;
                    pd.ci.dstLayout = layout;
                    pd.ci.dstStride = 0;
                    pd.ci.pDstSize = &pd.size;
                    chk(convert(g.dev, &pd.ci), "vkConvertCooperativeVectorMatrixNV (size)");
                    if (pd.size == 0) { fprintf(stderr, "the driver gave size 0 for matrix %u\n", id); return 1; }
                    pd.src_off = size_t(off);
                    pd.dst_off = weights.size();
                    weights.resize(weights.size() + pd.size, 0);
                    pending.push_back(pd);
                    fprintf(stderr, "matrix %u: %u x %u, type %u, %zu bytes -> layout %u, %zu bytes at %zu\n", id, rows, cols, type,
                            rows * row_bytes, layout, pd.size, pd.dst_off);
                }
            } else {
                fprintf(stderr, "layout file: line kind %c\n", kind);
                return 1;
            }
        }
        fclose(lf);
        weights.resize((weights.size() + 63) / 64 * 64 + 64, 0);
        for (size_t i = 0; !use_cmd && i < pending.size(); i++) {      // on the host
            Pending& pd = pending[i];
            size_t n = pd.size;
            pd.ci.pDstSize = &n;
            pd.ci.srcData.hostAddress = src.data() + pd.src_off;
            pd.ci.dstData.hostAddress = weights.data() + pd.dst_off;
            VkResult r = convert(g.dev, &pd.ci);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "vkConvertCooperativeVectorMatrixNV on the host gave VkResult %d: the conversion runs on the GPU\n", int(r));
                use_cmd = true;
            }
        }
        if (use_cmd) {                                          // the sources, each at a multiple of 64 bytes, for the GPU
            for (Pending& pd : pending) {
                cmd_src.resize((cmd_src.size() + 63) / 64 * 64, 0);
                size_t at = cmd_src.size();
                cmd_src.insert(cmd_src.end(), src.begin() + long(pd.src_off), src.begin() + long(pd.src_off + pd.ci.srcSize));
                pd.src_off = at;
            }
            cmd_src.resize((cmd_src.size() + 63) / 64 * 64 + 64, 0);
        }
        fprintf(stderr, "conversion of %zu matrices: %s\n", pending.size(), use_cmd ? "on the GPU" : "on the host");
    }
    std::vector<char> first = read_file(data + "/latents0_first.r16"), rest = read_file(data + "/latents0_rest.r32");
    std::vector<char> first1 = read_file(data + "/latents1_first.r16", false), rest1 = read_file(data + "/latents1_rest.r32", false);
    first.insert(first.end(), first1.begin(), first1.end());
    rest.insert(rest.end(), rest1.begin(), rest1.end());
    Buffer bw = upload(g, weights, use_cmd), bf = upload(g, first), br = upload(g, rest);
    if (use_cmd) {
        auto cmd_convert = GbCmdConvertCoopVecMatrix(vkGetDeviceProcAddr(g.dev, "vkCmdConvertCooperativeVectorMatrixNV"));
        if (!cmd_convert || !have12.bufferDeviceAddress) { fprintf(stderr, "the conversion on the GPU is not available\n"); return 1; }
        Buffer bs = upload(g, cmd_src, true);
        VkBufferDeviceAddressInfo ainfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        ainfo.buffer = bs.buf;
        VkDeviceAddress src_va = vkGetBufferDeviceAddress(g.dev, &ainfo);
        ainfo.buffer = bw.buf;
        VkDeviceAddress dst_va = vkGetBufferDeviceAddress(g.dev, &ainfo);
        std::vector<GbCoopVecConvert> infos;
        std::vector<size_t> sizes(pending.size());
        for (size_t i = 0; i < pending.size(); i++) {
            sizes[i] = pending[i].size;
            GbCoopVecConvert ci = pending[i].ci;
            ci.pDstSize = &sizes[i];
            ci.srcData.deviceAddress = src_va + pending[i].src_off;
            ci.dstData.deviceAddress = dst_va + pending[i].dst_off;
            infos.push_back(ci);
        }
        VkCommandBuffer c = begin_once(g);
        cmd_convert(c, uint32_t(infos.size()), infos.data());
        submit_wait(g, c);
    }

    // ---- the output: two RGBA8 textures with a mip chain, one view per level ----------------------------------------
    Image outs[2] = {make_image(g, size, levels), make_image(g, size, levels)};
    {
        VkCommandBuffer cmd = begin_once(g);
        for (auto& im : outs) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = im.img;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        }
        submit_wait(g, cmd);
    }

    // ---- one pipeline and one descriptor set per level ------------------------------------------------------------
    VkDescriptorSetLayoutBinding binds[5]{};
    for (uint32_t i = 0; i < 5; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 5;
    lci.pBindings = binds;
    VkDescriptorSetLayout set_layout;
    chk(vkCreateDescriptorSetLayout(g.dev, &lci, nullptr, &set_layout), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout;
    VkPipelineLayout layout;
    chk(vkCreatePipelineLayout(g.dev, &plci, nullptr, &layout), "vkCreatePipelineLayout");
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * levels}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * levels}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = levels;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    VkDescriptorPool dpool;
    chk(vkCreateDescriptorPool(g.dev, &dpci, nullptr, &dpool), "vkCreateDescriptorPool");

    VkSpecializationMapEntry spec_map[48];
    for (uint32_t i = 0; i < 48; i++) spec_map[i] = {i, i * 4, 4};
    VkSpecializationInfo spec_info{48, spec_map, sizeof(spec), spec};
    std::vector<VkPipeline> pipelines(levels);
    std::vector<VkDescriptorSet> sets(levels);
    for (uint32_t k = 0; k < levels; k++) {
        std::vector<char> code = read_file(spv + "/level_" + std::to_string(k) + ".spv");
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = code.size();
        mci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule mod;
        chk(vkCreateShaderModule(g.dev, &mci, nullptr, &mod), "vkCreateShaderModule");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        if (coop) cpci.stage.pSpecializationInfo = &spec_info;
        cpci.layout = layout;
        chk(vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipelines[k]), "vkCreateComputePipelines");
        vkDestroyShaderModule(g.dev, mod, nullptr);

        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &set_layout;
        chk(vkAllocateDescriptorSets(g.dev, &dai, &sets[k]), "vkAllocateDescriptorSets");
        VkDescriptorBufferInfo bi[3] = {{bw.buf, 0, VK_WHOLE_SIZE}, {bf.buf, 0, VK_WHOLE_SIZE}, {br.buf, 0, VK_WHOLE_SIZE}};
        VkDescriptorImageInfo ii[2] = {{VK_NULL_HANDLE, outs[0].views[k], VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, outs[1].views[k], VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[5]{};
        for (uint32_t i = 0; i < 5; i++) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstSet = sets[k];
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = binds[i].descriptorType;
            if (i < 3) wr[i].pBufferInfo = &bi[i];
            else wr[i].pImageInfo = &ii[i - 3];
        }
        vkUpdateDescriptorSets(g.dev, 5, wr, 0, nullptr);
    }

    // ---- the timed pass ---------------------------------------------------------------------------------------------
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qpool;
    chk(vkCreateQueryPool(g.dev, &qpci, nullptr, &qpool), "vkCreateQueryPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = g.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    chk(vkAllocateCommandBuffers(g.dev, &cai, &cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    chk(vkCreateFence(g.dev, &fci, nullptr, &fence), "vkCreateFence");

    uint64_t texels = 0;
    for (uint32_t k = 0; k < levels; k++) texels += uint64_t(size >> k) * (size >> k);
    std::vector<double> times;
    for (int f = 0; f < warm + frames; f++) {
        chk(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        chk(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
        for (uint32_t k = 0; k < levels; k++) {
            uint32_t groups = ((size >> k) + 7) / 8;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[k]);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[k], 0, nullptr);
            vkCmdDispatch(cmd, groups, groups, 1);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        chk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        chk(vkResetFences(g.dev, 1, &fence), "vkResetFences");
        chk(vkQueueSubmit(g.queue, 1, &si, fence), "vkQueueSubmit");
        chk(vkWaitForFences(g.dev, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        uint64_t stamp[2] = {0, 0};
        chk(vkGetQueryPoolResults(g.dev, qpool, 0, 2, sizeof(stamp), stamp, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
        uint64_t mask = qf[size_t(family)].timestampValidBits >= 64 ? ~0ull : ((1ull << qf[size_t(family)].timestampValidBits) - 1);
        double ms = double((stamp[1] - stamp[0]) & mask) * double(props.limits.timestampPeriod) * 1e-6;
        if (f >= warm) times.push_back(ms);
    }
    std::sort(times.begin(), times.end());

    // ---- read the textures back and write them: level 0 first, 8 bytes per texel ---------------------------------
    Buffer back[2];
    for (int i = 0; i < 2; i++)
        back[i] = make_buffer(g, texels * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    {
        VkCommandBuffer c = begin_once(g);
        for (int i = 0; i < 2; i++) {
            VkDeviceSize off = 0;
            for (uint32_t k = 0; k < levels; k++) {
                uint32_t s = size >> k;
                VkBufferImageCopy r{};
                r.bufferOffset = off;
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, k, 0, 1};
                r.imageExtent = {s, s, 1};
                vkCmdCopyImageToBuffer(c, outs[i].img, VK_IMAGE_LAYOUT_GENERAL, back[i].buf, 1, &r);
                off += VkDeviceSize(s) * s * 4;
            }
        }
        submit_wait(g, c);
    }
    uint8_t *pa, *pb;
    chk(vkMapMemory(g.dev, back[0].mem, 0, texels * 4, 0, reinterpret_cast<void**>(&pa)), "vkMapMemory");
    chk(vkMapMemory(g.dev, back[1].mem, 0, texels * 4, 0, reinterpret_cast<void**>(&pb)), "vkMapMemory");
    std::vector<uint8_t> out(size_t(texels) * 8);
    for (uint64_t i = 0; i < texels; i++) {
        memcpy(&out[i * 8], pa + i * 4, 4);
        memcpy(&out[i * 8 + 4], pb + i * 4, 4);
    }
    std::ofstream of(out_file, std::ios::binary);
    of.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    of.close();

    printf("{\"real\": \"%s\", \"levels\": %u, \"texels\": %llu, \"frames\": %d, \"median_ms\": %.4f, \"min_ms\": %.4f, "
           "\"max_ms\": %.4f, \"device\": \"%s\", \"driver_version\": %u, \"api_version\": \"%u.%u.%u\", \"timestamp_period_ns\": %g}\n",
           real.c_str(), levels, static_cast<unsigned long long>(texels), frames, times[times.size() / 2], times.front(),
           times.back(), props.deviceName, props.driverVersion, VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), double(props.limits.timestampPeriod));
    return 0;
}
