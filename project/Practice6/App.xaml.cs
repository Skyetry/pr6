using System.Text;
using System.Windows;
using Practice6.Core;

namespace Practice6;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        if (e.Args.Length == 0)
        {
            new MainWindow().Show();
            return;
        }

        try
        {
            Console.OutputEncoding = Encoding.UTF8;
            Shutdown(CommandLine.Run(e.Args));
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            Shutdown(1);
        }
    }
}
