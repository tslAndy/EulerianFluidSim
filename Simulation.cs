using System.Numerics;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using Raylib_cs;

public class Simulation : IDisposable
{
    public const int Width = 512,
        Height = 512;
    private const int WX = Width + 1,
        HX = Height;
    private const int WY = Width,
        HY = Height + 1;

    private const float G_UP = 9.81f;
    private const float G_DOWN = 3.81f;
    private const float DT = 0.033f;

    private const float EXPANSION = 0.00367f;
    private const float DENSITY = 1.23f;
    private const float CAPACITY = 1.03f;
    private const float CONDUCTIVITY = 0.259f;
    private const float TBASE = 20f;
    private const float MAX_TEMP = 450f;
    private const float HEATER_TEMP = 450f;
    private const float VORTICITY = 3f;
    private const int HEATER_BLOCK_SIZE = 80;

    private const int SOLVE_ITERATIONS = 20;
    private const float RELAX = 0.8f;
    private const float OVERRELAX = 1.8f;

    private Context context;
    private Accelerator accelerator;

    private MemoryBuffer1D<float, Stride1D.Dense> vx_Device,
        vxNext_Device,
        vy_Device,
        vyNext_Device,
        temp_Device;
    private MemoryBuffer1D<byte, Stride1D.Dense> obstacles_Device;
    private MemoryBuffer1D<Color, Stride1D.Dense> colors_Device;

    private Action<Index1D, PressureData> pressureKernel;
    private Action<Index1D, AdvectData> advectYKernel,
        advectXKernel;
    private Action<Index1D, VortData> vortXKernel,
        vortYKernel;
    private Action<Index1D, HeaterData> heaterKernel;
    private Action<Index1D, TempBoundData> tempBoundXKernel,
        tempBoundYKernel,
        tempBoundObsKernel;
    private Action<Index1D, TempData> tempKernel;
    private Action<Index1D, ConvectData> convectKernel;
    private Action<Index1D, RenderData> renderKernel;

    public Color[] colors_Local;
    private byte[] obstacles_Local;

    public Simulation()
    {
        context = Context.Create(builder => builder.OpenCL());
        accelerator = context.GetPreferredDevice(preferCPU: false).CreateAccelerator(context);

        vx_Device = accelerator.Allocate1D<float, Stride1D.Dense>(WX * HX, new Stride1D.Dense());

        vxNext_Device = accelerator.Allocate1D<float, Stride1D.Dense>(
            WX * HX,
            new Stride1D.Dense()
        );

        vy_Device = accelerator.Allocate1D<float, Stride1D.Dense>(WY * HY, new Stride1D.Dense());

        vyNext_Device = accelerator.Allocate1D<float, Stride1D.Dense>(
            WY * HY,
            new Stride1D.Dense()
        );

        temp_Device = accelerator.Allocate1D<float, Stride1D.Dense>(
            Width * Height,
            new Stride1D.Dense()
        );

        obstacles_Device = accelerator.Allocate1D<byte, Stride1D.Dense>(
            Width * Height,
            new Stride1D.Dense()
        );

        colors_Device = accelerator.Allocate1D<Color, Stride1D.Dense>(
            Width * Height,
            new Stride1D.Dense()
        );

        pressureKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, PressureData>(
            PressureKernel
        );
        advectYKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, AdvectData>(AdvectYKernel);
        advectXKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, AdvectData>(AdvectXKernel);

        vortXKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, VortData>(VortXKernel);
        vortYKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, VortData>(VortYKernel);

        heaterKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, HeaterData>(HeaterKernel);

        tempBoundXKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, TempBoundData>(
            TempBoundXKernel
        );
        tempBoundYKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, TempBoundData>(
            TempBoundYKernel
        );
        tempBoundObsKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, TempBoundData>(
            TempBoundObsKernel
        );

        tempKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, TempData>(TempKernel);
        convectKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ConvectData>(
            ConvectKernel
        );
        renderKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, RenderData>(RenderKernel);

        colors_Local = new Color[Width * Height];

        obstacles_Local = new byte[Width * Height];
        Array.Fill(obstacles_Local, (byte)1);
        for (int x = 0; x < Width; x++)
        {
            obstacles_Local[GetIX(x, 0)] = 0;
            obstacles_Local[GetIX(x, Height - 1)] = 0;
        }
        for (int y = 0; y < Height; y++)
        {
            obstacles_Local[GetIX(0, y)] = 0;
            obstacles_Local[GetIX(Width - 1, y)] = 0;
        }

        obstacles_Device.CopyFromCPU(obstacles_Local);
    }

    public void SetObstacle(int x, int y, byte val) => obstacles_Local[GetIX(x, y)] = val;

    public void UpdateObstacles() => obstacles_Device.CopyFromCPU(obstacles_Local);

    public void Update()
    {
        DispatchConvect();
        DispatchPressure();
        DispatchTemp();
        DispatchAdvect();
        DispatchVort();
        DispatchHeater();
        DispatchRender();
    }

    # region Dispatchers

    private void DispatchVort()
    {
        const int dispatchVortXLen = (Height - 2) * (Width - 3);
        const int dispatchVortYLen = (Height - 3) * (Width - 2);

        VortData dataX = new VortData
        {
            vx = vx_Device.View,
            vy = vy_Device.View,
            vNext = vxNext_Device.View,
        };

        VortData dataY = new VortData
        {
            vx = vx_Device.View,
            vy = vy_Device.View,
            vNext = vyNext_Device.View,
        };

        vortYKernel(dispatchVortYLen, dataY);
        accelerator.Synchronize();

        vortXKernel(dispatchVortXLen, dataX);
        accelerator.Synchronize();

        (vx_Device, vxNext_Device) = (vxNext_Device, vx_Device);
        (vy_Device, vyNext_Device) = (vyNext_Device, vy_Device);
    }

    private void DispatchPressure()
    {
        const int dispatchLen = (Width - 2) * (Height - 2) / 2;

        PressureData data1 = new PressureData
        {
            offset = 0,
            vx = vx_Device.View,
            vy = vy_Device.View,
            obstacles = obstacles_Device.View,
        };

        PressureData data2 = new PressureData
        {
            offset = 1,
            vx = vx_Device.View,
            vy = vy_Device.View,
            obstacles = obstacles_Device.View,
        };

        for (int i = 0; i < SOLVE_ITERATIONS; i++)
        {
            pressureKernel(dispatchLen, data1);
            accelerator.Synchronize();
            pressureKernel(dispatchLen, data2);
            accelerator.Synchronize();
        }
    }

    private void DispatchAdvect()
    {
        const int dispatchYLen = (Height - 3) * (Width - 2);
        const int dispatchXLen = (Height - 2) * (Width - 3);

        AdvectData dataY = new AdvectData
        {
            vx = vx_Device.View,
            vy = vy_Device.View,
            vNext = vyNext_Device.View,
            obstacles = obstacles_Device.View,
        };

        AdvectData dataX = new AdvectData
        {
            vx = vx_Device.View,
            vy = vy_Device.View,
            vNext = vxNext_Device.View,
            obstacles = obstacles_Device.View,
        };

        advectYKernel(dispatchYLen, dataY);
        accelerator.Synchronize();

        advectXKernel(dispatchXLen, dataX);
        accelerator.Synchronize();

        (vx_Device, vxNext_Device) = (vxNext_Device, vx_Device);
        (vy_Device, vyNext_Device) = (vyNext_Device, vy_Device);
    }

    private void DispatchHeater()
    {
        const int dispatchLen = HEATER_BLOCK_SIZE * HEATER_BLOCK_SIZE;
        HeaterData data = new HeaterData
        {
            temp = temp_Device.View,
            offsetX = Width / 2 - HEATER_BLOCK_SIZE / 2,
            offsetY = 10,
        };

        heaterKernel(dispatchLen, data);
        accelerator.Synchronize();
    }

    private void DispatchTemp()
    {
        const int dispatchLen = (Height - 2) * (Width - 2) / 2;

        const int dispatchBoundXLen = 2 * (Width - 2);
        const int dispatchBoundYLen = 2 * (Height - 2);
        const int dispatchBoundObsLen = (Height - 2) * (Width - 2);

        TempData data1 = new TempData
        {
            offset = 0,
            vx = vx_Device.View,
            vy = vy_Device.View,
            temp = temp_Device.View,
            obstacles = obstacles_Device.View,
        };

        TempData data2 = new TempData
        {
            offset = 1,
            vx = vx_Device.View,
            vy = vy_Device.View,
            temp = temp_Device.View,
            obstacles = obstacles_Device.View,
        };

        TempBoundData boundData = new TempBoundData
        {
            temp = temp_Device.View,
            obstacles = obstacles_Device.View,
        };

        for (int i = 0; i < SOLVE_ITERATIONS; i++)
        {
            tempBoundXKernel(dispatchBoundXLen, boundData);
            accelerator.Synchronize();

            tempBoundYKernel(dispatchBoundYLen, boundData);
            accelerator.Synchronize();

            tempBoundObsKernel(dispatchBoundObsLen, boundData);
            accelerator.Synchronize();

            tempKernel(dispatchLen, data1);
            accelerator.Synchronize();

            tempKernel(dispatchLen, data2);
            accelerator.Synchronize();
        }
    }

    private void DispatchConvect()
    {
        const int dispatchLen = (Height - 2) * (Width - 2) / 2;

        ConvectData data1 = new ConvectData
        {
            offset = 0,
            vy = vy_Device.View,
            temp = temp_Device.View,
            obstacles = obstacles_Device.View,
        };

        ConvectData data2 = new ConvectData
        {
            offset = 1,
            vy = vy_Device.View,
            temp = temp_Device.View,
            obstacles = obstacles_Device.View,
        };

        convectKernel(dispatchLen, data1);
        accelerator.Synchronize();

        convectKernel(dispatchLen, data2);
        accelerator.Synchronize();
    }

    private void DispatchRender()
    {
        const int dispatchLen = Height * Width;

        RenderData data = new RenderData
        {
            temp = temp_Device.View,
            obstacles = obstacles_Device.View,
            colors = colors_Device.View,
        };

        renderKernel(dispatchLen, data);
        accelerator.Synchronize();

        colors_Device.CopyToCPU(colors_Local);
    }

    #endregion

    # region Kernels
    public static void PressureKernel(Index1D index, PressureData data)
    {
        (int offset, ArrayView<float> vx, ArrayView<float> vy, ArrayView<byte> obstacles) = data;

        const int steps = (Width - 2) / 2;
        int y = 1 + index / steps;
        int x = 1 + (y + offset) % 2 + 2 * (index % steps);

        int vRightInd = GetVXI(x + 1, y);
        int vLeftInd = GetVXI(x, y);
        int vUpInd = GetVYI(x, y + 1);
        int vDownInd = GetVYI(x, y);

        if (obstacles[GetIX(x, y)] == 0)
        {
            vx[vLeftInd] = 0f;
            vx[vRightInd] = 0f;
            vy[vUpInd] = 0f;
            vy[vDownInd] = 0f;
            return;
        }

        int oRight = obstacles[GetIX(x + 1, y)];
        int oLeft = obstacles[GetIX(x - 1, y)];
        int oUp = obstacles[GetIX(x, y + 1)];
        int oDown = obstacles[GetIX(x, y - 1)];

        float n = oRight + oLeft + oUp + oDown + 0.00001f;
        float d =
            (
                vx[vRightInd] * oRight
                - vx[vLeftInd] * oLeft
                + vy[vUpInd] * oUp
                - vy[vDownInd] * oDown
            )
            / n
            * OVERRELAX;

        vx[vRightInd] = (vx[vRightInd] - d) * oRight;
        vx[vLeftInd] = (vx[vLeftInd] + d) * oLeft;
        vy[vUpInd] = (vy[vUpInd] - d) * oUp;
        vy[vDownInd] = (vy[vDownInd] + d) * oDown;

        //vx[vRightInd] -= d * oRight;
        //vx[vLeftInd] += d * oLeft;
        //vy[vUpInd] -= d * oUp;
        //vy[vDownInd] += d * oDown;
    }

    public static void AdvectYKernel(Index1D index, AdvectData data)
    {
        (
            ArrayView<float> vx,
            ArrayView<float> vy,
            ArrayView<float> vyNext,
            ArrayView<byte> obstacles
        ) = data;

        const int steps = Width - 2;
        int y = 2 + index / steps;
        int x = 1 + index % steps;

        if (obstacles[GetIX(x, y)] == 0)
            return;

        float xVel =
            0.25f
            * (
                vx[GetVXI(x, y - 1)]
                + vx[GetVXI(x + 1, y - 1)]
                + vx[GetVXI(x, y)]
                + vx[GetVXI(x + 1, y)]
            );

        float yVel = vy[GetVYI(x, y)];

        float fx = XMath.Clamp(x - xVel * DT, 0, Width - 2);
        float fy = XMath.Clamp(y - yVel * DT, 0, Height - 2);

        int cx = (int)fx;
        int cy = (int)fy;

        float vy1 = Lerp(vy[GetVYI(cx, cy)], vy[GetVYI(cx + 1, cy)], fx - cx);
        float vy2 = Lerp(vy[GetVYI(cx, cy + 1)], vy[GetVYI(cx + 1, cy + 1)], fx - cx);
        float vy3 = Lerp(vy1, vy2, fy - cy);

        vyNext[GetVYI(x, y)] = vy3;
    }

    private static void AdvectXKernel(Index1D index, AdvectData data)
    {
        (
            ArrayView<float> vx,
            ArrayView<float> vy,
            ArrayView<float> vxNext,
            ArrayView<byte> obstacles
        ) = data;

        const int steps = Width - 3;
        int y = 1 + index / steps;
        int x = 2 + index % steps;

        if (obstacles[GetIX(x, y)] == 0)
            return;

        float yVel =
            0.25f
            * (
                vy[GetVYI(x, y + 1)]
                + vy[GetVYI(x + 1, y + 1)]
                + vy[GetVYI(x, y)]
                + vy[GetVYI(x + 1, y)]
            );

        float xVel = vx[GetVXI(x, y)];

        float fx = XMath.Clamp(x - xVel * DT, 0, Width - 2);
        float fy = XMath.Clamp(y - yVel * DT, 0, Height - 2);

        int cx = (int)fx;
        int cy = (int)fy;

        float vx1 = Lerp(vx[GetVXI(cx, cy)], vx[GetVXI(cx + 1, cy)], fx - cx);
        float vx2 = Lerp(vx[GetVXI(cx, cy + 1)], vx[GetVXI(cx + 1, cy + 1)], fx - cx);
        float vx3 = Lerp(vx1, vx2, fy - cy);

        vxNext[GetVXI(x, y)] = vx3;
    }

    private static void HeaterKernel(Index1D index, HeaterData data)
    {
        (ArrayView<float> temp, int offsetX, int offsetY) = data;
        int y = offsetY + index / HEATER_BLOCK_SIZE;
        int x = offsetX + index % HEATER_BLOCK_SIZE;
        temp[GetIX(x, y)] += HEATER_TEMP * DT;
    }

    private static void TempBoundXKernel(Index1D index, TempBoundData data)
    {
        (ArrayView<float> temp, ArrayView<byte> obstacles) = data;

        const int steps = Width - 2;
        int y = index / steps * (Height - 1);
        int x = 1 + index % steps;
        int dy = 2 * (1 - index / steps) - 1;
        temp[GetIX(x, y)] = temp[GetIX(x, y + dy)];
    }

    private static void TempBoundYKernel(Index1D index, TempBoundData data)
    {
        (ArrayView<float> temp, ArrayView<byte> obstacles) = data;
        const int steps = Height - 2;
        int y = 1 + index % steps;
        int x = index / steps * (Width - 1);
        int dx = 2 * (1 - index / steps) - 1;
        temp[GetIX(x, y)] = temp[GetIX(x + dx, y)];
    }

    private static void TempBoundObsKernel(Index1D index, TempBoundData data)
    {
        (ArrayView<float> temp, ArrayView<byte> obstacles) = data;
        const int steps = Width - 2;

        int y = 1 + index / steps;
        int x = 1 + index % steps;

        if (obstacles[GetIX(x, y)] == 1)
            return;

        byte obsLeft = obstacles[GetIX(x - 1, y)];
        byte obsRight = obstacles[GetIX(x + 1, y)];
        byte obsUp = obstacles[GetIX(x, y + 1)];
        byte obsDown = obstacles[GetIX(x, y - 1)];

        float n = obsUp + obsDown + obsLeft + obsRight + 0.00001f;
        float newTemp =
            (
                obsLeft * temp[GetIX(x - 1, y)]
                + obsRight * temp[GetIX(x + 1, y)]
                + obsUp * temp[GetIX(x, y + 1)]
                + obsDown * temp[GetIX(x, y - 1)]
            ) / n;
        temp[GetIX(x, y)] = newTemp;
    }

    private static void TempKernel(Index1D index, TempData data)
    {
        (
            int offset,
            ArrayView<float> vx,
            ArrayView<float> vy,
            ArrayView<float> temp,
            ArrayView<byte> obstacles
        ) = data;

        const int steps = (Width - 2) / 2;
        int y = 1 + index / steps;
        int x = 1 + (y + offset) % 2 + 2 * (index % steps);

        if (obstacles[GetIX(x, y)] == 0)
            return;

        const float MULT = DENSITY * CAPACITY * DT;

        float cx = CONDUCTIVITY + MULT * vx[GetVXI(x, y)] * obstacles[GetIX(x - 1, y)];
        float dx = CONDUCTIVITY - MULT * vx[GetVXI(x + 1, y)] * obstacles[GetIX(x + 1, y)];
        float cy = CONDUCTIVITY + MULT * vy[GetVYI(x, y)] * obstacles[GetIX(x, y - 1)];
        float dy = CONDUCTIVITY - MULT * vy[GetVYI(x, y + 1)] * obstacles[GetIX(x, y + 1)];

        const float GAMMA = DENSITY * CAPACITY / DT;
        float newTemp =
            (
                GAMMA * temp[GetIX(x, y)]
                + cx * temp[GetIX(x - 1, y)]
                + dx * temp[GetIX(x + 1, y)]
                + cy * temp[GetIX(x, y - 1)]
                + dy * temp[GetIX(x, y + 1)]
            ) / (GAMMA + 4 * CONDUCTIVITY);

        temp[GetIX(x, y)] = (1 - RELAX) * temp[GetIX(x, y)] + RELAX * newTemp;
    }

    private static void ConvectKernel(Index1D index, ConvectData data)
    {
        (int offset, ArrayView<float> vy, ArrayView<float> temp, ArrayView<byte> obstacles) = data;

        const int steps = Width - 2;
        int y = 1 + offset + index / steps * 2;
        int x = 1 + index % steps;

        // no need to check for obstacle, even if velocity will be added to obstacle, pressure solver set it to zero

        float dy = DT * EXPANSION * G_UP * (temp[GetIX(x, y)] - TBASE);
        vy[GetVYI(x, y)] += dy;
        vy[GetVYI(x, y + 1)] += dy;
    }

    private static void VortXKernel(Index1D index, VortData data)
    {
        (ArrayView<float> vx, ArrayView<float> vy, ArrayView<float> vxNext) = data;

        const int steps = Width - 3;
        int y = 1 + index / steps;
        int x = 2 + index % steps;

        float dy1 = vy[GetVYI(x - 1, y + 1)] - vy[GetVYI(x - 1, y)];
        float dy2 = vy[GetVYI(x, y + 1)] - vy[GetVYI(x, y)];

        float dx1 = vx[GetVXI(x, y)] - vx[GetVXI(x - 1, y)];
        float dx2 = vx[GetVXI(x + 1, y)] - vx[GetVXI(x, y)];

        float dx = MathF.Abs(dy1) - MathF.Abs(dy2);
        float dy = MathF.Abs(dx1) - MathF.Abs(dx2);

        float len = MathF.Sqrt(dy * dy + dx * dx) + 0.00001f;
        dx /= len;

        vxNext[GetVXI(x, y)] = vx[GetVXI(x, y)] + dx * VORTICITY * DT;
    }

    private static void VortYKernel(Index1D index, VortData data)
    {
        (ArrayView<float> vx, ArrayView<float> vy, ArrayView<float> vyNext) = data;

        const int steps = Width - 2;
        int y = 2 + index / steps;
        int x = 1 + index % steps;

        float dx1 = vx[GetVXI(x + 1, y)] - vx[GetVXI(x - 1, y)];
        float dx2 = vx[GetVXI(x + 1, y - 1)] - vx[GetVXI(x, y - 1)];

        float dy1 = vy[GetVYI(x, y + 1)] - vy[GetVYI(x, y)];
        float dy2 = vy[GetVYI(x, y)] - vy[GetVYI(x, y - 1)];

        float dx = MathF.Abs(dy1) - MathF.Abs(dy2);
        float dy = MathF.Abs(dx1) - MathF.Abs(dx2);

        float len = MathF.Sqrt(dy * dy + dx * dx) + 0.00001f;
        dy /= len;

        vyNext[GetVYI(x, y)] = vy[GetVYI(x, y)] + dy * VORTICITY * DT - G_DOWN * DT;
    }

    private static void RenderKernel(Index1D index, RenderData data)
    {
        (ArrayView<float> temp, ArrayView<byte> obstacles, ArrayView<Color> colors) = data;

        Color col = Color.Gray;
        if (obstacles[index] != 0)
        {
            float t = temp[index] / MAX_TEMP;

            Color a,
                b;
            float m;
            if (t < 0.333f)
            {
                a = Color.Black;
                b = Color.Blue;
                m = t;
            }
            else if (t < 0.666f)
            {
                a = Color.Blue;
                b = Color.Green;
                m = t - 0.3333f;
            }
            else
            {
                a = Color.Green;
                b = Color.Red;
                m = t - 0.6666f;
            }

            m = XMath.Clamp(m * 3.0f, 0.0f, 1.0f);

            col = new Color(
                (byte)(a.R + (b.R - a.R) * m),
                (byte)(a.G + (b.G - a.G) * m),
                (byte)(a.B + (b.B - a.B) * m)
            );
        }
        colors[index] = col;
    }

    # endregion

    public void Dispose()
    {
        colors_Device.Dispose();

        obstacles_Device.Dispose();

        temp_Device.Dispose();

        vyNext_Device.Dispose();
        vy_Device.Dispose();

        vxNext_Device.Dispose();
        vx_Device.Dispose();

        accelerator.Dispose();
        context.Dispose();
    }

    private static int GetIX(int x, int y) => y * Width + x;

    private static int GetVXI(int x, int y) => y * WX + x;

    private static int GetVYI(int x, int y) => y * WY + x;

    private static float Lerp(float a, float b, float t) => a + (b - a) * t;
}
