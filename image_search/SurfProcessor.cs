using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Features2D;
using Emgu.CV.Structure;
using Emgu.CV.Util;
using System.Drawing;

namespace Image_Search
{
    public class SurfProcessor
    {
        private readonly Bgr keyPointsColor = new Bgr(Color.DeepSkyBlue);
        private readonly Bgr foundRectColor = new Bgr(Color.Red);

        /// <summary>
        /// Поиск объекта на сцене с отрисовкой точек и рамки (без линий).
        /// </summary>
        public Image<Bgr, byte>? FindObject(string objectImagePath, Image<Bgr, byte> sceneFrame)
        {
            try
            {
                var imgObjectColor = new Image<Bgr, byte>(objectImagePath);
                var imgObjectGray = imgObjectColor.Convert<Gray, byte>();
                var imgSceneGray = sceneFrame.Convert<Gray, byte>();

                // 
                var detector = new ORB(500);


                VectorOfKeyPoint keypointsObj = new();
                VectorOfKeyPoint keypointsScene = new();

                Mat descriptorsObj = new();
                Mat descriptorsScene = new();

                detector.DetectAndCompute(imgObjectGray, null, keypointsObj, descriptorsObj, false);
                detector.DetectAndCompute(imgSceneGray, null, keypointsScene, descriptorsScene, false);

                using var matcher = new BFMatcher(DistanceType.Hamming);
                matcher.Add(descriptorsObj);

                using var matches = new VectorOfVectorOfDMatch();
                matcher.KnnMatch(descriptorsScene, matches, k: 2, null);

                using var mask = new Mat(matches.Size, 1, DepthType.Cv8U, 1);
                mask.SetTo(new MCvScalar(0));

                //  Features2DToolbox.VoteForUniqueness(matches, 0.8, mask);

                int goodMatches = CvInvoke.CountNonZero(mask);
                if (goodMatches < 5)
                    Console.WriteLine("⚠ Мало совпадений, но продолжаем для отрисовки");

                Mat homography = Features2DToolbox.GetHomographyMatrixFromMatchedFeatures(
                    keypointsObj, keypointsScene, matches, mask, 3);

                if (homography != null)
                {
                    Rectangle rectObj = new Rectangle(Point.Empty, imgObjectGray.Size);
                    PointF[] pts = new PointF[]
                    {
                        new PointF(rectObj.Left, rectObj.Top),
                        new PointF(rectObj.Right, rectObj.Top),
                        new PointF(rectObj.Right, rectObj.Bottom),
                        new PointF(rectObj.Left, rectObj.Bottom)
                    };

                    pts = CvInvoke.PerspectiveTransform(pts, homography);
                    Point[] points = Array.ConvertAll(pts, Point.Round);

                    sceneFrame.DrawPolyline(points, true, foundRectColor, 3);
                }


                // 🔵 Рисуем совпавшие точки и на сцене, и на объекте
                var matchedObjPoints = new List<PointF>();
                var matchedScenePoints = new List<PointF>();

                for (int i = 0; i < matches.Size; i++)
                {
                    if (matches[i].Size < 2) continue;
                    var m1 = matches[i][0];
                    var m2 = matches[i][1];

                    if (m1.Distance < 0.8 * m2.Distance) // условие "уникальности"
                    {
                        matchedObjPoints.Add(keypointsObj[m1.TrainIdx].Point);
                        matchedScenePoints.Add(keypointsScene[m1.QueryIdx].Point);
                    }
                }

                // 🔹 рисуем совпавшие точки на кадре камеры
                foreach (var pt in matchedScenePoints)
                {
                    sceneFrame.Draw(new CircleF(pt, 3), keyPointsColor, 2);
                }

                // 🔹 рисуем совпавшие точки на объекте (создаём копию)
                var imgObjectCopy = imgObjectColor.Clone();
                foreach (var pt in matchedObjPoints)
                {
                    imgObjectColor.Draw(new CircleF(pt, 5), keyPointsColor, 5);
                }

                // 🔹 показываем обновлённый объект на форме
                MainWindow.Instance?.UpdateObjectImage(imgObjectColor);


                return sceneFrame;
            }

            catch (Exception ex)
            {
                Console.WriteLine($"Ошибка SURF/ORB обработки: {ex.Message}");
                return sceneFrame;
            }
        }

        public Image<Bgr, byte> DrawObjectKeypoints(string objectImagePath)
        {
            var img = new Image<Bgr, byte>(objectImagePath);
            var gray = img.Convert<Gray, byte>();

            var orb = new ORB(1000);
            VectorOfKeyPoint keypoints = new();
            Mat descriptors = new();

            orb.DetectAndCompute(gray, null, keypoints, descriptors, false);

            // Рисуем синие точки
            foreach (var kp in keypoints.ToArray())
            {
                img.Draw(new CircleF(kp.Point, 3), new Bgr(Color.DeepSkyBlue), 2);
            }

            return img;
        }

    }
}
