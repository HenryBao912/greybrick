// The wall's material. The same shader for every mode:
//   Original, ASTC, Codec A (decoded at load): three texture reads.
//   Codec A per pixel (keyword PER_PIXEL_DECODE): no textures; the decoder runs here, in every pixel.
//   Codec A, texel cache (keyword TEXEL_CACHE): a page table read and two filtered reads of the cache texture
//   per mip level; no decoder runs here. With the compressed cache (keyword TEXEL_CACHE_ASTC) three reads of
//   one ASTC texture.
// Then simple lighting, so all 8 channels show in the picture.
Shader "Demo/Wall"
{
    Properties
    {
        _ColorMap ("Colour (sRGB bytes)", 2D) = "white" {}
        _NormalMap ("Normal", 2D) = "bump" {}
        _MaskMap ("Mask: R = AO, G = roughness", 2D) = "white" {}
        _NormalInRA ("Normal X in R and Y in A (ASTC normal mode)", Float) = 0
        _View ("0 lit, 1 colour, 2 normal, 3 roughness, 4 AO, 5 texel cache: pixels on a coarser level", Float) = 0
        _UvScale ("Repeats of the texture across the wall", Float) = 1
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Pass
        {
            Tags { "LightMode" = "ForwardBase" }
            CGPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile _ PER_PIXEL_DECODE TEXEL_CACHE TEXEL_CACHE_ASTC
            #pragma multi_compile __ CODEC_V2
            #include "UnityCG.cginc"
            #include "UnityLightingCommon.cginc"
            #if PER_PIXEL_DECODE
            #include "CodecDecode.hlsl"
            #endif
            #if TEXEL_CACHE || TEXEL_CACHE_ASTC
            #include "TexelCacheCommon.hlsl"
            // One entry per tile: the tile's first texel in the cache texture, x in the low 16 bits and y in the
            // high 16 bits. 0 = the tile is not in the cache. A buffer, for the same reason as the latents.
            // Several materials can share one cache; the entries of this surface's material start at CachePageBase.
            StructuredBuffer<uint> PageTable;
            int CachePageBase;
            #if TEXEL_CACHE_ASTC
            // The compressed cache: one ASTC 4x4 texture. A slot holds three maps side by side, each 68 texels
            // wide: colour, then the normal (X in rgb, Y in alpha), then AO in rgb with roughness in alpha.
            sampler2D _CacheAstc;
            #else
            sampler2D _CacheA;       // rgb = colour (stored in sRGB), a = normal x
            sampler2D _CacheB;       // r = normal y, g = normal z, b = roughness, a = AO
            #endif
            float4 CacheTexel;       // 1 / width and 1 / height of the cache texture
            #endif

            sampler2D _ColorMap, _NormalMap, _MaskMap;
            float _NormalInRA, _View, _UvScale;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float4 tangent : TANGENT;
                float2 uv : TEXCOORD0;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                float3 normal : TEXCOORD2;      // world space
                float3 tangent : TEXCOORD3;     // world space, along +u
                float3 bitangent : TEXCOORD4;   // world space, towards the top of the image
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv * _UvScale;
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                o.normal = UnityObjectToWorldNormal(v.normal);
                o.tangent = UnityObjectToWorldDir(v.tangent.xyz);
                o.bitangent = cross(o.normal, o.tangent) * v.tangent.w;
                return o;
            }

            // Every texture holds the stored bytes unchanged. Colour is stored in sRGB,
            // so it is converted to linear here, the same way for every mode.
            float3 SrgbToLinear(float3 c)
            {
                return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
            }

            #if PER_PIXEL_DECODE
            // What a trilinear texture sampler does, with the decoder in place of each texel read:
            // 4 texels on each of the two nearest mip levels, blended. Up to 8 decodes per pixel.
            void DecodeFiltered(float2 uv, out float result[CODEC_OUT])
            {
                int n;
                for (n = 0; n < CODEC_OUT; n++) result[n] = 0.0;

                // The mip level a GPU would choose: how many level-0 texels one pixel step covers.
                float2 p = uv * TextureSize;
                float2 dx = ddx(p), dy = ddy(p);
                float lod = clamp(0.5 * log2(max(dot(dx, dx), dot(dy, dy))), 0.0, CODEC_LEVELS - 1.0);
                int lower = (int)floor(lod);
                float between = lod - lower;                    // 0 = exactly on the lower level

                for (int s = 0; s < 2; s++)
                {
                    float levelWeight = (s == 0) ? 1.0 - between : between;
                    if (levelWeight == 0.0) continue;
                    int level = min(lower + s, CODEC_LEVELS - 1);
                    int size = TextureSize >> level;
                    float2 q = p / (1 << level) - 0.5;          // texel centres sit at whole number + 0.5
                    float2 base = floor(q);
                    float2 f = q - base;
                    for (int c = 0; c < 4; c++)                 // the 4 texels of a bilinear lookup
                    {
                        int2 corner = int2(c & 1, c >> 1);
                        int2 t = int2(base) + corner;
                        t = ((t % size) + size) % size;         // the texture repeats
                        float weight = levelWeight * (corner.x == 1 ? f.x : 1.0 - f.x) * (corner.y == 1 ? f.y : 1.0 - f.y);
                        float texel[CODEC_OUT];
                        DecodeTexel(t, level, texel);
                        for (n = 0; n < CODEC_OUT; n++) result[n] += weight * texel[n];
                    }
                }
            }
            #endif

            #if TEXEL_CACHE || TEXEL_CACHE_ASTC
            // What a trilinear texture sampler does, from the cache: on each of the two nearest mip levels, find
            // the tile in the page table and take one bilinear sample of the cache texture (the hardware filters;
            // the tile's border makes that correct at tile edges). Then blend the two levels.
            // If a tile is not in the cache, the next coarser level that is there stands in for it. The smallest
            // levels are always in the cache, so the search always ends.
            // coarser: set to 1 if a stand-in level was used.
            void SampleCache(float2 uv, out float4 a, out float4 b, out float coarser)
            {
                a = 0.0; b = 0.0; coarser = 0.0;
                float2 p = uv * CacheTextureSize;
                float lod = clamp(MipLevel(ddx(p), ddy(p)), 0.0, CacheLevels - 1.0);
                int lower = (int)floor(lod);
                float between = lod - lower;                    // 0 = exactly on the lower level
                for (int s = 0; s < 2; s++)
                {
                    float levelWeight = (s == 0) ? 1.0 - between : between;
                    if (levelWeight == 0.0) continue;
                    int wanted = min(lower + s, CacheLevels - 1);
                    for (int k = wanted; k < CacheLevels; k++)
                    {
                        float2 t = TexelOfLevel(p, k);
                        int2 tile = TileOf(t, k);
                        int row = PageRowOf(k), per = TilesPerSide(k);
                        int tileSize = min(CacheTile, CacheTextureSize >> k);
                        float2 origin = float2(tile * tileSize);
                        uint entry = PageTable[CachePageBase + (row + tile.y) * CachePageWidth + tile.x];
                        if (entry == 0u)
                        {
                            // Within half a texel of a tile edge the neighbouring tile holds the same texels in its
                            // border, so it can serve the lookup. This matters at the edge of a surface, where this
                            // pass and the feedback pass can land on different sides of a tile edge.
                            float2 inside = t - origin;
                            int2 side = int2(inside.x < 0.5 ? -1 : (inside.x > tileSize - 0.5 ? 1 : 0),
                                             inside.y < 0.5 ? -1 : (inside.y > tileSize - 0.5 ? 1 : 0));
                            if (side.x != 0)
                            {
                                int2 other = int2((tile.x + side.x + per) % per, tile.y);          // the texture repeats
                                uint e = PageTable[CachePageBase + (row + other.y) * CachePageWidth + other.x];
                                if (e != 0u) { entry = e; origin = float2((tile.x + side.x) * tileSize, tile.y * tileSize); }
                            }
                            if (entry == 0u && side.y != 0)
                            {
                                int2 other = int2(tile.x, (tile.y + side.y + per) % per);
                                uint e = PageTable[CachePageBase + (row + other.y) * CachePageWidth + other.x];
                                if (e != 0u) { entry = e; origin = float2(tile.x * tileSize, (tile.y + side.y) * tileSize); }
                            }
                        }
                        if (entry == 0u) continue;              // not in the cache: try the next coarser level
                        float2 first = float2(entry & 0xFFFFu, entry >> 16);
                        float2 place = (first + t - origin) * CacheTexel.xy;
            #if TEXEL_CACHE_ASTC
                        // Three filtered reads. a and b get the layout of the uncompressed cache, without normal z.
                        float4 colour = tex2Dlod(_CacheAstc, float4(place, 0.0, 0.0));
                        float4 normal = tex2Dlod(_CacheAstc, float4(place + float2(68.0 * CacheTexel.x, 0.0), 0.0, 0.0));
                        float4 mask = tex2Dlod(_CacheAstc, float4(place + float2(136.0 * CacheTexel.x, 0.0), 0.0, 0.0));
                        a += levelWeight * float4(colour.rgb, normal.r);
                        b += levelWeight * float4(normal.a, 0.0, mask.a, mask.r);
            #else
                        a += levelWeight * tex2Dlod(_CacheA, float4(place, 0.0, 0.0));
                        b += levelWeight * tex2Dlod(_CacheB, float4(place, 0.0, 0.0));
            #endif
                        if (k != wanted) coarser = 1.0;
                        break;
                    }
                }
            }
            #endif

            float4 frag(v2f i) : SV_Target
            {
                float3 stored;      // colour as stored (sRGB)
                float3 tn;          // tangent-space normal
                float roughness, ao;
            #if PER_PIXEL_DECODE
                float v[CODEC_OUT];
                DecodeFiltered(i.uv, v);
                stored = float3(v[0], v[1], v[2]);
                tn = float3(v[3], v[4], v[5]) * 2.0 - 1.0;
                roughness = v[6];
                ao = v[7];
            #elif TEXEL_CACHE || TEXEL_CACHE_ASTC
                float4 ca, cb;
                float coarser;
                SampleCache(i.uv, ca, cb, coarser);
                stored = ca.rgb;
            #if TEXEL_CACHE_ASTC
                // Only X and Y are stored, as in ASTC normal mode; Z is rebuilt.
                tn.xy = float2(ca.a, cb.r) * 2.0 - 1.0;
                tn.z = sqrt(saturate(1.0 - dot(tn.xy, tn.xy)));
            #else
                tn = float3(ca.a, cb.r, cb.g) * 2.0 - 1.0;
            #endif
                roughness = cb.b;
                ao = cb.a;
                // Check view: red where a coarser level stood in for a missing tile, green where none did.
                if (_View > 4.5) return float4(coarser, 1.0 - coarser, 0.0, 1.0);
            #else
                stored = tex2D(_ColorMap, i.uv).rgb;
                float4 n = tex2D(_NormalMap, i.uv);
                float4 mask = tex2D(_MaskMap, i.uv);
                ao = mask.r;
                roughness = mask.g;
                if (_NormalInRA > 0.5)
                {
                    // ASTC normal mode stores only X and Y; Z is rebuilt.
                    tn.xy = n.ra * 2.0 - 1.0;
                    tn.z = sqrt(saturate(1.0 - dot(tn.xy, tn.xy)));
                }
                else
                {
                    tn = n.rgb * 2.0 - 1.0;
                }
            #endif

                // Debug views: one map at a time, as stored.
                if (_View > 0.5 && _View < 1.5) return float4(SrgbToLinear(stored), 1.0);
                if (_View > 1.5 && _View < 2.5) return float4(SrgbToLinear(tn * 0.5 + 0.5), 1.0);
                if (_View > 2.5 && _View < 3.5) return float4(SrgbToLinear(roughness.xxx), 1.0);
                if (_View > 3.5) return float4(SrgbToLinear(ao.xxx), 1.0);

                float3 albedo = SrgbToLinear(stored);
                float3 N = normalize(tn.x * i.tangent + tn.y * i.bitangent + tn.z * i.normal);
                float3 L = normalize(_WorldSpaceLightPos0.xyz);                  // directional light
                float3 V = normalize(_WorldSpaceCameraPos - i.worldPos);
                float3 H = normalize(L + V);

                float3 diffuse = albedo * _LightColor0.rgb * saturate(dot(N, L));
                // Blinn-Phong highlight: a smoother surface gives a tighter and stronger highlight.
                float highlight = pow(saturate(dot(N, H)), lerp(128.0, 4.0, roughness)) * (1.0 - roughness);
                float3 specular = _LightColor0.rgb * highlight * 0.5;
                float3 ambient = albedo * 0.25 * ao;                             // AO darkens the ambient light only
                return float4(ambient + diffuse + specular, 1.0);
            }
            ENDCG
        }
    }
}
