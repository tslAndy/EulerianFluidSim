using System.Diagnostics;
using System.Numerics;
using Raylib_cs;

public class Program
{
    private const int SCREEN_WIDTH = 1024;
    private const int SCREEN_HEIGHT = 1024;
    private const int SCALE = SCREEN_WIDTH / Simulation.Width;

    private static Simulation sim = new();

    public static void Main(string[] args)
    {
        Raylib.InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "Hello world");
        Texture2D texture = Raylib.LoadTexture("./Display.png");

        FpsCounter fpsCounter = new();

        while (!Raylib.WindowShouldClose())
        {
            Raylib.BeginDrawing();
            Raylib.ClearBackground(Color.Black);

            CheckInput();

            fpsCounter.Start();
            sim.Update();
            fpsCounter.Stop();

            Raylib.UpdateTexture(texture, sim.colors_Local);
            Raylib.DrawTextureEx(
                texture,
                new Vector2(SCREEN_WIDTH, SCREEN_HEIGHT),
                180,
                SCALE,
                Color.White
            );
            //Raylib.DrawTextureEx(texture, new Vector2(0, 0), 0, SCALE, Color.White);
            Raylib.DrawText(fpsCounter.FPS, 20, 20, 30, Color.Green);
            Raylib.EndDrawing();
        }

        sim.Dispose();

        Raylib.UnloadTexture(texture);
        Raylib.CloseWindow();
    }

    private static void CheckInput()
    {
        bool leftPressed = Raylib.IsMouseButtonDown(MouseButton.Left);
        bool rightPressed = Raylib.IsMouseButtonDown(MouseButton.Right);
        byte mode = (byte)(leftPressed ? 0 : (rightPressed ? 1 : 2));
        if (mode == 2)
            return;

        Vector2 pos = Raylib.GetMousePosition();
        int x = (int)((SCREEN_WIDTH - pos.X) / SCREEN_WIDTH * Simulation.Width);
        int y = (int)((SCREEN_HEIGHT - pos.Y) / SCREEN_HEIGHT * Simulation.Height);

        int rad = 4;

        for (int dy = -rad; dy < rad; dy++)
        {
            int ty = y + dy;
            if (ty < 0 || ty >= Simulation.Height)
                continue;

            for (int dx = -rad; dx < rad; dx++)
            {
                if (dx * dx + dy * dy > rad * rad)
                    continue;

                int tx = x + dx;
                if (tx < 0 || tx >= Simulation.Width)
                    continue;

                sim.SetObstacle(tx, ty, mode);
            }
        }

        sim.UpdateObstacles();
    }
}
