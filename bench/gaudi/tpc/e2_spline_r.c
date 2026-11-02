// E2: as e2_spline.c, but each edge supplies only r; the row and t are formed on the scalar
// unit for a uniform grid (row = floor(r * inv_h), t = r * inv_h - row).
void main(tensor table, tensor rr, tensor out, int edges_per_member, int E, float inv_h)
{
    const int5 s = get_index_space_offset();
    const int5 e = get_index_space_size() + s;
    int5 ct = {0, 0, 0, 0, 0};
    int5 cx = {0, 0, 0, 0, 0};
    int5 co = {0, 0, 0, 0, 0};
    for (int cb = s[0]; cb < e[0]; cb++) {
        ct[0] = cb * 64;
        co[0] = cb * 64;
        for (int m = s[1]; m < e[1]; m++) {
            const int e0 = m * edges_per_member;
            int e1 = e0 + edges_per_member;
            if (e1 > E) e1 = E;
            float64 acc = 0;
            for (int ed = e0; ed < e1; ed++) {
                cx[0] = ed;
                const float x = s_f32_ld_g((__global__ float*)gen_addr(cx, rr)) * inv_h;
                int row = (int)x;                 // float->int may round to nearest on TPC:
                if ((float)row > x) row = row - 1;  // force floor
                const float t = x - (float)row;
                ct[2] = row;
                ct[1] = 0; float64 A = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 1; float64 B = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 2; float64 C = v_f32_ld_tnsr_b(ct, table);
                ct[1] = 3; float64 D = v_f32_ld_tnsr_b(ct, table);
                acc += A + t * (B + t * (C + t * D));
            }
            co[1] = m;
            v_f32_st_tnsr(co, out, acc);
        }
    }
}
