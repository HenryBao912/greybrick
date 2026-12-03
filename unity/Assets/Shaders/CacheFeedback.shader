// The texel cache, feedback pass: every surface drawn at 1/8 resolution. Each pixel reports which tiles a trilinear
// lookup at that place wants, as two 16-bit numbers in the four bytes of an RGBA8 pixel:
//   material << 13 | level << 10 | tile y << 5 | tile x        0xFFFF = nothing wanted
// The material is which of the cache's materials the surface shows (at most 8). The pass has a depth buffer,
// so a surface behind another one asks for nothing.
// (An RGBA8 target and not an integer one: integer textures were refused on this GPU, see docs/unity-demo.md.)
// TexelCache.cs reads the picture back and decodes the tiles that are not in the cache yet.
Shader "Hidden/CacheFeedback"
{
    SubShader
    {
        Cull Off ZWrite On ZTest LEqual
        Pass
        {
            CGPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            #include "TexelCacheCommon.hlsl"

            float _UvScale;
            float FeedbackScale;     // screen pixels per feedback pixel (8)
            int FeedbackParity;      // changes every frame
            float CacheMaterial;     // which material of the cache this surface shows, 0 to 7

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            v2f vert(appdata_base v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord.xy * _UvScale;
                return o;
            }

            // One wanted tile as two bytes (low, high), each as a value an RGBA8 target stores exactly.
            float2 Pack(int level, int2 tile)
            {
                int code = (int)(CacheMaterial + 0.5) << 13 | level << 10 | tile.y << 5 | tile.x;
                return float2(code & 255, code >> 8) / 255.0;
            }

            float4 frag(v2f i) : SV_Target
            {
                float2 p = i.uv * CacheTextureSize;
                // One step here is FeedbackScale screen pixels, so the level of the full picture is lower by log2 of that.
                float lod = clamp(MipLevel(ddx(p), ddy(p)) - log2(FeedbackScale), 0.0, CacheLevels - 1.0);
                int lower = (int)floor(lod);
                float between = lod - lower;
                int first = lower;
                int second = between > 0.0 ? lower + 1 : lower;
                // Close to a whole level the picture pass can land on the other side of it (its derivatives are
                // taken at full resolution). Every second pixel then asks for the pair on that other side.
                int2 pixel = int2(i.pos.xy);
                bool other = ((pixel.x + pixel.y + FeedbackParity) & 1) == 1;
                if (other && between < 0.04 && lower > 0) { first = lower - 1; second = lower; }
                if (other && between > 0.96) { first = lower + 1; second = lower + 2; }
                first = min(first, CacheLevels - 1);
                second = min(second, CacheLevels - 1);

                float4 wanted = float4(1.0, 1.0, 1.0, 1.0);          // 0xFFFF twice: nothing
                if (first < CacheAlways) wanted.rg = Pack(first, TileOf(TexelOfLevel(p, first), first));
                if (second < CacheAlways && second != first) wanted.ba = Pack(second, TileOf(TexelOfLevel(p, second), second));
                return wanted;
            }
            ENDCG
        }
    }
}
