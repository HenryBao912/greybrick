// The wall's material. The same shader for every mode:
//   Original, ASTC, Codec A (decoded at load): three texture reads.
//   Codec A per pixel (keyword PER_PIXEL_DECODE): no textures; the decoder runs here, in every pixel.
// Then simple lighting, so all 8 channels show in the picture.
Shader "Demo/Wall"
{
    Properties
    {
        _ColorMap ("Colour (sRGB bytes)", 2D) = "white" {}
        _NormalMap ("Normal", 2D) = "bump" {}
        _MaskMap ("Mask: R = AO, G = roughness", 2D) = "white" {}
        _NormalInRA ("Normal X in R and Y in A (ASTC normal mode)", Float) = 0
        _View ("0 lit, 1 colour, 2 normal, 3 roughness, 4 AO", Float) = 0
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
            #pragma multi_compile _ PER_PIXEL_DECODE
            #include "UnityCG.cginc"
            #include "UnityLightingCommon.cginc"
            #if PER_PIXEL_DECODE
            #include "CodecDecode.hlsl"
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
