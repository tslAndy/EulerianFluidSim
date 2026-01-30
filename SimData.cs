using ILGPU;
using Raylib_cs;

public struct PressureData
{
    public int offset;
    public ArrayView<float> vx, vy;
    public ArrayView<byte> obstacles;

    public void Deconstruct(
            out int offset, out ArrayView<float> vx,
            out ArrayView<float> vy, out ArrayView<byte> obstacles)
    {
        offset = this.offset;
        vx = this.vx;
        vy = this.vy;
        obstacles = this.obstacles;
    }
}

public struct AdvectData
{
    public ArrayView<float> vx, vy, vNext;
    public ArrayView<byte> obstacles;

    public void Deconstruct(
            out ArrayView<float> vx, out ArrayView<float> vy,
            out ArrayView<float> vNext, out ArrayView<byte> obstacles)
    {
        vx = this.vx;
        vy = this.vy;
        vNext = this.vNext;
        obstacles = this.obstacles;
    }
}

public struct TempBoundData
{
    public ArrayView<float> temp;
    public ArrayView<byte> obstacles;

    public void Deconstruct(
            out ArrayView<float> temp,
            out ArrayView<byte> obstacles)
    {
        temp = this.temp;
        obstacles = this.obstacles;
    }
}

public struct TempData
{
    public int offset;
    public ArrayView<float> vx, vy, temp;
    public ArrayView<byte> obstacles;

    public void Deconstruct(
            out int offset,
            out ArrayView<float> vx, out ArrayView<float> vy,
            out ArrayView<float> temp, out ArrayView<byte> obstacles)
    {
        offset = this.offset;
        vx = this.vx;
        vy = this.vy;
        temp = this.temp;
        obstacles = this.obstacles;
    }
}

public struct ConvectData
{
    public int offset;
    public ArrayView<float> vy, temp;
    public ArrayView<byte> obstacles;

    public void Deconstruct(
            out int offset, out ArrayView<float> vy,
            out ArrayView<float> temp, out ArrayView<byte> obstacles)
    {
        offset = this.offset;
        vy = this.vy;
        temp = this.temp;
        obstacles = this.obstacles;
    }
}

public struct RenderData
{
    public ArrayView<float> temp;
    public ArrayView<byte> obstacles;
    public ArrayView<Color> colors;

    public void Deconstruct(
            out ArrayView<float> temp,
            out ArrayView<byte> obstacles,
            out ArrayView<Color> colors)
    {
        temp = this.temp;
        obstacles = this.obstacles;
        colors = this.colors;
    }
}

public struct HeaterData
{
    public ArrayView<float> temp;
    public int offsetX, offsetY;

    public void Deconstruct(
            out ArrayView<float> temp,
            out int offsetX, out int offsetY)
    {
        temp = this.temp;
        offsetX = this.offsetX;
        offsetY = this.offsetY;
    }
}

public struct VortData
{
    public ArrayView<float> vx, vy, vNext;

    public void Deconstruct(
            out ArrayView<float> vx,
            out ArrayView<float> vy,
            out ArrayView<float> vNext)
    {
        vx = this.vx;
        vy = this.vy;
        vNext = this.vNext;
    }
}
