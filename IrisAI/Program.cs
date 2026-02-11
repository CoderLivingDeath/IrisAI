using System.Globalization;
using IrisAI.Controllers;

namespace IrisAI
{
    public class Program
    {
        public static void Main(string[] args)
        {
            var builder = WebApplication.CreateBuilder(args);

            builder.Services.AddControllersWithViews()
                .AddJsonOptions(options =>
                {
                    options.JsonSerializerOptions.PropertyNameCaseInsensitive = true;
                });
            builder.Services.AddSingleton<IrisAIService>();

            var app = builder.Build();

            if (!app.Environment.IsDevelopment())
            {
                app.UseExceptionHandler("/Home/Error");
                app.UseHsts();
            }

            app.UseHttpsRedirection();
            app.UseRouting();
            app.UseStaticFiles();

            app.UseAuthorization();

            app.MapStaticAssets();
            app.MapControllerRoute(
                name: "default",
                pattern: "{controller=Home}/{action=Index}/{id?}")
                .WithStaticAssets();

            using var scope = app.Services.CreateScope();
            var irisService = scope.ServiceProvider.GetRequiredService<IrisAIService>();
            var logger = scope.ServiceProvider.GetRequiredService<ILogger<Program>>();

            logger.LogInformation("Waiting for IrisAI Python server to start...");

            bool serverReady = false;
            for (int i = 0; i < 15; i++)
            {
                try
                {
                    if (irisService.TestConnection())
                    {
                        serverReady = true;
                        logger.LogInformation("IrisAI Python server is ready and responding");
                        break;
                    }
                }
                catch (Exception ex)
                {
                    logger.LogDebug("Connection attempt {Attempt} failed: {Error}", i + 1, ex.Message);
                }

                logger.LogDebug("Waiting for server... attempt {Attempt}/15", i + 1);
                Task.Delay(1000).Wait();
            }

            if (!serverReady)
            {
                logger.LogWarning("IrisAI Python server did not respond. Predictions may fail.");
                logger.LogWarning("Check that Python and dependencies are installed correctly.");
            }

            app.Run();
        }
    }
}
