using Emgu.CV;
using Emgu.CV.Structure;
using Microsoft.Win32;
using System.Windows;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace Image_Search
{
    public partial class MainWindow : Window
    {
        private string? objectPath;
        private readonly SurfProcessor processor = new SurfProcessor();
        private VideoCapture? capture;
        private bool isCameraRunning = false;
        private Mat? currentFrame;
        public static MainWindow? Instance { get; private set; }

        public MainWindow()
        {
            InitializeComponent();
            Instance = this;
        }

        // Метод для обновления изображения объекта в UI из любого потока
        public void UpdateObjectImage(Image<Bgr, byte> processed)
        {
            Dispatcher.Invoke(() =>
            {
                ObjectImage.Source = BitmapSourceConvert.ToBitmapSource(processed.ToBitmap());
            });
        }

        private void OnLoadObjectClick(object sender, RoutedEventArgs e)
        {
            var dlg = new OpenFileDialog
            {
                Filter = "Изображения|*.jpg;*.png;*.jpeg;*.bmp"
            };
            if (dlg.ShowDialog() == true)
            {
                objectPath = dlg.FileName;

                // Визуализируем найденные точки на объекте
                var processed = processor.DrawObjectKeypoints(objectPath);
                ObjectImage.Source = BitmapSourceConvert.ToBitmapSource(processed.ToBitmap());
            }
        }

        private void OnOpenCameraClick(object sender, RoutedEventArgs e)
        {
            if (!isCameraRunning)
            {
                capture = new VideoCapture(0); // первая вебкамера
                if (!capture.IsOpened)
                {
                    MessageBox.Show("Камера не найдена!", "Ошибка", MessageBoxButton.OK, MessageBoxImage.Error);
                    return;
                }
                Console.WriteLine("Tick: " + DateTime.Now.ToString("hh:mm:ss.fff"));

                isCameraRunning = true;
                currentFrame = new Mat();

                var timer = new System.Windows.Threading.DispatcherTimer
                {
                    Interval = TimeSpan.FromMilliseconds(150)
                };

                timer.Tick += (s, ev) =>
                {
                    if (!isCameraRunning || capture == null) return;

                    capture.Read(currentFrame);
                    if (currentFrame == null || currentFrame.IsEmpty) return;

                    var frameImage = currentFrame.ToImage<Bgr, byte>();

                    if (objectPath != null)
                    {
                        // ищем объект прямо в кадре, без временных файлов
                        var processor = new SurfProcessor();

                        var result = this.processor.FindObject(objectPath, frameImage);

                        if (result != null)
                            SceneImage.Source = BitmapSourceConvert.ToBitmapSource(result.ToBitmap());
                        GC.KeepAlive(result);
                    }
                    else
                    {
                        SceneImage.Source = BitmapSourceConvert.ToBitmapSource(frameImage.ToBitmap());

                    }
                };

                timer.Start();
            }
            else
            {
                isCameraRunning = false;
                capture?.Dispose();
                capture = null;
            }
        }

        private void OnClearClick(object sender, RoutedEventArgs e)
        {
            ObjectImage.Source = null;
            SceneImage.Source = null;
            objectPath = null;

        }
    }




    /// Конвертер из EmguCV Image -> BitmapSource (для WPF)
    public static class BitmapSourceConvert
    {
        public static BitmapSource ToBitmapSource(System.Drawing.Bitmap bitmap)
        {
            var hBitmap = bitmap.GetHbitmap();
            var source = System.Windows.Interop.Imaging.CreateBitmapSourceFromHBitmap(
                hBitmap, IntPtr.Zero, Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions());
            return source;
        }
    }
}
