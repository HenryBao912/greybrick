// Checks only: copies one mip level of a texture, texel for texel, so it can be read back.
Shader "Hidden/CopyLevel"
{
    Properties { _MainTex ("Texture", 2D) = "white" {} }
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float _Level;

            float4 frag(v2f_img i) : SV_Target
            {
                // The target has the size of this level, so each pixel centre is one texel centre.
                return tex2Dlod(_MainTex, float4(i.uv, 0.0, _Level));
            }
            ENDCG
        }
    }
}
