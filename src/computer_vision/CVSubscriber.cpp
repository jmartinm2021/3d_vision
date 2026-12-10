/*
  Copyright (c) 2025 José Miguel Guerrero Hernández

  This file is licensed under the terms of the MIT license.
  See the LICENSE file in the root of this repository
*/

#include "computer_vision/CVSubscriber.hpp"
#include <pcl/ModelCoefficients.h>
#include <pcl/point_types.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/segmentation/sac_segmentation.h>


namespace computer_vision
{

/**
   TO-DO: Default - the output images are half the size of the input and pointcloud are the same as the input
 */
CVGroup CVSubscriber::processing(
  const cv::Mat color,
  const cv::Mat depth,
  const cv::Mat disparity,
  const cv::Mat left_rect,
  const cv::Mat right_rect,
  const cv::Mat left_raw,
  const cv::Mat right_raw,
  const pcl::PointCloud<pcl::PointXYZRGB> in_pointcloud)
const
{
  // Create output images
  cv::Mat out_color, out_depth, out_disparity, out_left_rect, out_right_rect, out_left_raw,
    out_right_raw;
  // Create output pointcloud
  pcl::PointCloud<pcl::PointXYZRGB> out_pointcloud;
  static bool calibration_applied = false;
  static std::vector<std::vector<cv::Point2f>> image_points; // Puntos detectados en las imágenes
  static std::vector<std::vector<cv::Point3f>> object_points; // Coordenadas del tablero
  static cv::Mat camera_matrix = cv::Mat::eye(3, 3, CV_64F);
  static cv::Mat dist_coeffs;
  static bool calibration_done = false;
  static bool started = false;
  static int option = 0;
  static int rotation = 0;

  // Processing - important: check if the input images are empty before to process them
  if (!color.empty()) {
    cv::resize(color, out_color, cv::Size(), 0.5, 0.5);
    cv::imshow("Practice 3", out_color);
  }
  
  static int shape_option = 0; // 0 = cubo, 1 = esfera
  if (!started) {
    cv::namedWindow("Practice 3", cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Option", "Practice 3", &option, 6);
    cv::createTrackbar("Rotation", "Practice 3", &rotation, 360);
    cv::createTrackbar("Shape", "Practice 3", &shape_option, 1);
    started = true;
  }

  option = cv::getTrackbarPos("Option", "Practice 3");
  rotation = cv::getTrackbarPos("Rotation", "Practice 3");
  shape_option = cv::getTrackbarPos("Shape", "Practice 3");

  cv::Matx33f K(cv::Matx33f::eye());    // intrinsic camera matrix
  cv::Vec<float, 5> k(0, 0, 0, 0, 0);   // distortion coefficients

  switch (option)
  {
  case 0:
    cv::imshow("Practice 3", out_color);
    break;

  case 1:
    // Comprobamos que la imagen a color no está vacía
    if (!color.empty()) {
      // Redimensionamos la imagen original a la mitad para hacerla más manejable visualmente
      cv::resize(color, out_color, cv::Size(), 0.5, 0.5);
  
      // Buscamos el patrón del tablero de ajedrez en la imagen redimensionada
      std::vector<cv::Point2f> corners;
      cv::Size pattern_size(9, 6); // Número de esquinas interiores en el patrón (ancho x alto)
      bool found = cv::findChessboardCorners(out_color, pattern_size, corners);
  
      if (found) {
        // Si se encuentra el patrón, refinamos las esquinas detectadas en escala de grises
        cv::Mat gray;
        cv::cvtColor(out_color, gray, cv::COLOR_BGR2GRAY); // Convertimos la imagen a escala de grises

        // Refinamos las esquinas con cornerSubPix
        cv::cornerSubPix(
          gray, corners, cv::Size(11, 11), cv::Size(-1, -1), // Ventana de búsqueda y zona muerta
          cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.1) // Criterios de terminación
        );
  
        // Dibujamos las esquinas refinadas en la imagen
        cv::drawChessboardCorners(out_color, pattern_size, corners, found);
      }
  
      // Mostramos la imagen (con el patrón dibujado si fue encontrado)
      cv::imshow("Practice 3", out_color);
  
      // Capturamos una tecla para comprobar si el usuario desea realizar alguna acción
      int key = cv::waitKey(1);
  
      // Si el usuario presiona 'c', acumulamos puntos para la calibración
      if (key == 'c') {
        std::cout << "Tecla 'c' presionada: acumulando puntos para calibración." << std::endl;

        // Solo acumulamos si se detectó correctamente el patrón
        if (found) {
          // Guardamos las esquinas detectadas (puntos 2D en la imagen)
          image_points.push_back(corners);
  
          // Generamos los puntos 3D correspondientes del mundo real (suponiendo z=0)
          std::vector<cv::Point3f> objp;
          for (int i = 0; i < pattern_size.height; i++) {
            for (int j = 0; j < pattern_size.width; j++) {
              objp.push_back(cv::Point3f(j, i, 0));
            }
          }

          // Guardamos los puntos 3D
          object_points.push_back(objp);
  
          std::cout << "Puntos del tablero acumulados correctamente." << std::endl;
        } else {
          std::cout << "No se encontró el patrón, intenta de nuevo." << std::endl;
        }
      }
  
      // Si el usuario presiona 's', iniciamos el proceso de calibración de la cámara
      else if (key == 's') {
        std::cout << "Tecla 's' presionada: iniciando calibración." << std::endl;
  
        // Verificamos que tengamos puntos suficientes para calibrar
        if (!image_points.empty() && !object_points.empty()) {
          // Obtenemos el tamaño del frame para la calibración
          cv::Size frame_size(out_color.cols, out_color.rows);
          std::vector<cv::Mat> rvecs, tvecs; // Vectores de rotación y traslación

          // Ejecutamos la calibración y obtenemos el error de reproyección
          double reproj_error = cv::calibrateCamera(
            object_points, image_points, frame_size, camera_matrix, dist_coeffs, rvecs, tvecs);
  
          // Marcamos que la calibración ha sido realizada
          calibration_done = true;
  
          // Guardamos los parámetros de calibración en un archivo YAML
          cv::FileStorage fs("calibration_data.yml", cv::FileStorage::WRITE);
          fs << "camera_matrix" << camera_matrix;
          fs << "dist_coeffs" << dist_coeffs;
          fs.release();
  
          std::cout << "Calibración completada con éxito." << std::endl;
          std::cout << "Error de reproyección: " << reproj_error << std::endl;
          std::cout << "Datos guardados en 'calibration_data.yml'." << std::endl;
        } else {
          std::cout << "No hay suficientes datos para calibrar la cámara." << std::endl;
        }
      }
  
      // Si el usuario presiona 'a', cargamos (o alternamos) la corrección de distorsión
      else if (key == 'a') {
        std::cout << "Tecla 'a' presionada: gestionando corrección de distorsión." << std::endl;

        // Abrimos el archivo de calibración
        cv::FileStorage fs("calibration_data.yml", cv::FileStorage::READ);
        if (fs.isOpened()) {
          // Leemos los parámetros desde el archivo
          fs["camera_matrix"] >> camera_matrix;
          fs["dist_coeffs"] >> dist_coeffs;
          fs.release();
  
          if (!calibration_applied) {
            // Aplicamos la corrección de distorsión
            cv::Mat undistorted;
            cv::undistort(out_color, undistorted, camera_matrix, dist_coeffs);
            cv::imshow("Practice 3", undistorted);
            std::cout << "Corrección aplicada sobre la imagen." << std::endl;
          } else {
            // Alternativamente, mostramos la imagen original sin corrección
            cv::imshow("Practice 3", out_color);
            std::cout << "Corrección eliminada, mostrando imagen original." << std::endl;
          }

          // Alternamos el estado de corrección
          calibration_applied = !calibration_applied;
        } else {
          std::cout << "No se encontró el archivo 'calibration_data.yml'." << std::endl;
        }
      }
    }
  break;
  
  case 2:
    // Verifica si hay una imagen de color disponible
    if (!color.empty()) {
      // Verifica si se ha completado la calibración de la cámara
      if (calibration_done) {
        // Define el tamaño del patrón del tablero de ajedrez (número de esquinas internas)
        cv::Size patternSize(9, 6);
        std::vector<cv::Point2f> corners;  // Coordenadas 2D de las esquinas detectadas en la imagen

        // Intenta encontrar el patrón del tablero de ajedrez en la imagen de color
        bool patternFound = cv::findChessboardCorners(
          out_color, patternSize, corners,
          cv::CALIB_CB_ADAPTIVE_THRESH + 
          cv::CALIB_CB_NORMALIZE_IMAGE + 
          cv::CALIB_CB_FAST_CHECK);

        if (patternFound) {
          // Si se encuentra el patrón, convierte la imagen a escala de grises
          cv::Mat gray;
          cv::cvtColor(out_color, gray, cv::COLOR_BGR2GRAY);

          // Mejora la precisión de las esquinas detectadas
          cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
          cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.1));

          // Genera los puntos 3D del patrón en el espacio del mundo
          std::vector<cv::Point3f> objectPoints;
          for (int i = 0; i < patternSize.height; ++i)
            for (int j = 0; j < patternSize.width; ++j)
              objectPoints.push_back(cv::Point3f(j, i, 0.0f));  // Z=0 porque está en un plano

          // Estima la pose de la cámara (rvec = rotación, tvec = traslación)
          cv::Mat rvec, tvec;
          cv::solvePnP(objectPoints, corners, camera_matrix, dist_coeffs, rvec, tvec);

          // Aplica una rotación en Z (ángulo definido por la variable 'rotation')
          float angleZ = rotation * CV_PI / 180.0f;
          cv::Mat rotZ = (cv::Mat_<double>(3, 3) <<
            cos(angleZ), -sin(angleZ), 0,
            sin(angleZ), cos(angleZ), 0,
            0, 0, 1);

          if (shape_option == 0) {
            // ---------- Dibujo de un cubo 3D ----------

            float size = 1.0f;  // Tamaño del cubo
            std::vector<cv::Point3f> cubePoints = {
              {4, 2.5, 0}, {4 + size, 2.5, 0}, {4 + size, 2.5 + size, 0}, {4, 2.5 + size, 0},
              {4, 2.5, -size}, {4 + size, 2.5, -size}, {4 + size, 2.5 + size, -size}, {4, 2.5 + size, -size}
            };

            // Calcula el centro del cubo para aplicar la rotación alrededor de su centro
            cv::Point3f center(0, 0, 0);
            for (auto& p : cubePoints) center += p;
            center *= 1.0 / cubePoints.size();

            // Aplica la rotación alrededor del centro
            for (auto& point : cubePoints) point -= center;
            for (auto& point : cubePoints) {
              cv::Mat p = (cv::Mat_<double>(3, 1) << point.x, point.y, point.z);
              p = rotZ * p;
              point = cv::Point3f(p.at<double>(0), p.at<double>(1), p.at<double>(2));
            }
            for (auto& point : cubePoints) point += center;

            // Proyecta los puntos 3D del cubo a la imagen 2D
            std::vector<cv::Point2f> imagePoints;
            cv::projectPoints(cubePoints, rvec, tvec, camera_matrix, dist_coeffs, imagePoints);

            // Dibuja las aristas del cubo
            for (int i = 0; i < 4; ++i)
              cv::line(out_color, imagePoints[i], imagePoints[(i + 1) % 4], cv::Scalar(0, 0, 255), 2); // cara inferior
            for (int i = 4; i < 8; ++i)
              cv::line(out_color, imagePoints[i], imagePoints[4 + (i + 1) % 4], cv::Scalar(0, 0, 255), 2); // cara superior
            for (int i = 0; i < 4; ++i)
              cv::line(out_color, imagePoints[i], imagePoints[i + 4], cv::Scalar(0, 0, 255), 2); // columnas verticales

          } else {
            // ---------- Dibujo de una esfera 3D ----------

            float radius = 1.0f;
            int stacks = 12, slices = 24;
            std::vector<cv::Point3f> spherePoints;

            // Genera puntos de la esfera usando coordenadas esféricas
            for (int i = 0; i <= stacks; ++i) {
              float phi = CV_PI * i / stacks;
              for (int j = 0; j <= slices; ++j) {
                float theta = 2.0f * CV_PI * j / slices;
                float x = radius * sin(phi) * cos(theta);
                float y = radius * sin(phi) * sin(theta);
                float z = radius * cos(phi);
                spherePoints.emplace_back(x, y, z);
              }
            }

            // Centro de la esfera en el espacio 3D
            cv::Point3f center(4, 2.5, -1.0f);

            // Aplica rotación y traslación a cada punto de la esfera
            for (auto& point : spherePoints) {
              cv::Mat p = (cv::Mat_<double>(3, 1) << point.x, point.y, point.z);
              p = rotZ * p;
              point = cv::Point3f(p.at<double>(0), p.at<double>(1), p.at<double>(2)) + center;
            }

            // Proyecta los puntos de la esfera a la imagen
            std::vector<cv::Point2f> imagePoints;
            cv::projectPoints(spherePoints, rvec, tvec, camera_matrix, dist_coeffs, imagePoints);

            // Dibuja conexiones entre puntos para simular la malla de la esfera
            for (int i = 0; i < stacks; ++i) {
              for (int j = 0; j < slices; ++j) {
                int next_i = (i + 1);
                int next_j = (j + 1);

                // Líneas entre puntos adyacentes en la misma "latitud"
                cv::line(out_color, imagePoints[i * (slices + 1) + j],
                  imagePoints[i * (slices + 1) + next_j], cv::Scalar(0, 0, 255), 1);

                // Líneas entre puntos en diferentes "latitudes"
                cv::line(out_color, imagePoints[i * (slices + 1) + j],
                  imagePoints[next_i * (slices + 1) + j], cv::Scalar(0, 0, 255), 1);
              }
            }
          }

          // Muestra el resultado en una ventana
          cv::imshow("Practice 3", out_color);
          cv::waitKey(1);

        } else {
          // Si no se encuentra el patrón del tablero de ajedrez
          std::cout << "Aún no se ha realizado la calibración.\n";
          cv::imshow("Practice 3", out_color);
        }
      }
    }
  break;

  case 3:
    // Verifica que las imágenes rectificadas izquierda y derecha no estén vacías
    if (!left_rect.empty() && !right_rect.empty()) {
      
      // Convertir la imagen izquierda a escala de grises si es una imagen en color
      cv::Mat left_gray, right_gray;
      if (left_rect.channels() == 3) {
          cv::cvtColor(left_rect, left_gray, cv::COLOR_BGR2GRAY);
      } else {
          // Si ya está en escala de grises, simplemente clonar
          left_gray = left_rect.clone();
      }

      // Convertir la imagen derecha a escala de grises si es una imagen en color
      if (right_rect.channels() == 3) {
          cv::cvtColor(right_rect, right_gray, cv::COLOR_BGR2GRAY);
      } else {
          right_gray = right_rect.clone();
      }

      // Crear el objeto StereoBM (Block Matching) para cálculo de disparidad
      // numDisparities: múltiplo de 16 que indica el rango de disparidad
      int numDisparities = 16 * 5; // 80 niveles de disparidad
      int blockSize = 15; // Tamaño del bloque de comparación (debe ser impar y mayor a 5)
      cv::Ptr<cv::StereoBM> stereoBM = cv::StereoBM::create(numDisparities, blockSize);

      // Calcular el mapa de disparidad a partir de las imágenes en escala de grises
      cv::Mat disparity_map;
      stereoBM->compute(left_gray, right_gray, disparity_map);

      // Normalizar el mapa de disparidad para que se pueda visualizar correctamente
      // Convierte los valores a un rango entre 0 y 255 y tipo CV_8UC1
      cv::Mat disparity_normalized;
      cv::normalize(disparity_map, disparity_normalized, 0, 255, cv::NORM_MINMAX, CV_8UC1);

      // Obtener el tamaño actual de la ventana "Practice 3" para ajustar el tamaño del mapa de disparidad
      cv::Rect window_rect = cv::getWindowImageRect("Practice 3");
      cv::Size window_size(window_rect.width, window_rect.height);

      // Redimensionar el mapa de disparidad normalizado al tamaño de la ventana
      cv::Mat disparity_resized;
      cv::resize(disparity_normalized, disparity_resized, window_size);

      // Mostrar el mapa de disparidad redimensionado en la ventana
      cv::imshow("Practice 3", disparity_resized);
    }
  break;

  case 4:
    // Verifica que ambas imágenes (color y profundidad) no estén vacías
    if (!color.empty() && !depth.empty()) {
      // Verifica que la calibración de la cámara se haya realizado o cargado
      if (calibration_done) {

        // Extraer los parámetros intrínsecos de la cámara desde la matriz de calibración
        double fx = camera_matrix.at<double>(0, 0); // Focal length en X
        double fy = camera_matrix.at<double>(1, 1); // Focal length en Y
        double cx = camera_matrix.at<double>(0, 2); // Centro óptico en X
        double cy = camera_matrix.at<double>(1, 2); // Centro óptico en Y

        // Crear un puntero a una nueva nube de puntos PCL de tipo XYZRGB
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
        
        // Factor de muestreo para reducir la cantidad de puntos procesados (mayor valor = menos puntos)
        int sampling_factor = 2;

        // Recorre la imagen de profundidad con el factor de muestreo
        for (int v = 0; v < depth.rows; v += sampling_factor) {
          for (int u = 0; u < depth.cols; u += sampling_factor) {
            // Obtener el valor de profundidad (en milímetros)
            uint16_t depth_val = depth.at<uint16_t>(v, u);
            // Ignorar píxeles sin información de profundidad
            if (depth_val == 0) continue;

            // Convertir la profundidad de milímetros a metros
            float z = depth_val * 0.001f;

            // Crear un nuevo punto PCL con coordenadas 3D y color
            pcl::PointXYZRGB point;
            point.z = z;
            point.x = (u - cx) * z / fx; // Conversión a coordenadas de cámara
            point.y = (v - cy) * z / fy;

            // Obtener el color RGB del píxel correspondiente en la imagen de color
            const cv::Vec3b& color_pixel = color.at<cv::Vec3b>(v, u);
            point.r = color_pixel[2]; // OpenCV usa BGR por defecto
            point.g = color_pixel[1];
            point.b = color_pixel[0];

            // Agregar el punto a la nube
            cloud->points.push_back(point);
          }
        }

        // Ajustar propiedades de la nube de puntos generada
        cloud->width = static_cast<uint32_t>(cloud->points.size()); // Número total de puntos
        cloud->height = 1; // Nube de puntos unidimensional
        cloud->is_dense = false; // Algunos puntos podrían ser inválidos (z <= 0)

        // Guardar la nube generada para usarla más adelante
        out_pointcloud = *cloud;

        // Convertir la nube de puntos PCL a un mensaje ROS 2
        sensor_msgs::msg::PointCloud2 cloud_msg;
        pcl::toROSMsg(*cloud, cloud_msg); // Conversión PCL -> ROS msg
        cloud_msg.header.frame_id = "map"; // Asignar el marco de referencia

        // Crear (una vez) el nodo y el publicador de ROS para publicar la nube de puntos
        static auto node = rclcpp::Node::make_shared("pointcloud_publisher");
        static auto pointcloud_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>("point_cloud", 10);

        // Publicar la nube de puntos en el tópico "point_cloud"
        pointcloud_pub->publish(cloud_msg);

        // --- Proyección de la nube de vuelta a imagen 2D para visualización ---

        // Crear imagen de salida negra del mismo tamaño que la original
        cv::Mat image_out = cv::Mat::zeros(color.size(), CV_8UC3);

        // Proyectar cada punto 3D a coordenadas de imagen usando los parámetros intrínsecos
        for (const auto& pt : cloud->points) {
          if (pt.z <= 0) continue; // Omitir puntos inválidos o con profundidad negativa

          // Convertir coordenadas 3D a coordenadas de imagen (u,v)
          int u = static_cast<int>(fx * pt.x / pt.z + cx);
          int v = static_cast<int>(fy * pt.y / pt.z + cy);

          // Verificar que el punto proyectado esté dentro de la imagen
          if (u >= 0 && u < image_out.cols && v >= 0 && v < image_out.rows) {
            image_out.at<cv::Vec3b>(v, u) = cv::Vec3b(pt.b, pt.g, pt.r); // Asignar color
          }
        }

        // Obtener el tamaño actual de la ventana de visualización para ajustar la imagen
        cv::Rect window_rect = cv::getWindowImageRect("Practice 3");
        cv::Size window_size(window_rect.width, window_rect.height);

        // Redimensionar la imagen de salida para ajustarse a la ventana
        cv::Mat image_out_resized;
        cv::resize(image_out, image_out_resized, window_size);

        // Mostrar la imagen proyectada (2D) de la nube de puntos en la ventana
        cv::imshow("Practice 3", image_out_resized);

      } else {
        // Si no se ha realizado la calibración, mostrar mensaje de advertencia
        std::cout << "Aún no se ha realizado la calibración. Ejecuta el case 1 o presiona 'a' para cargarla.\n";
        // Mostrar imagen de color sin procesar como alternativa
        cv::imshow("Practice 3", out_color);
      }
  }
  break;

  case 5:
    // Verificamos que las imágenes de color y profundidad no estén vacías
    if (!color.empty() && !depth.empty()) {
      
      // Comprobamos si la calibración de la cámara ya se ha realizado
      if (calibration_done) {
        
        // Extraemos los parámetros intrínsecos de la cámara desde la matriz de calibración
        double fx = camera_matrix.at<double>(0, 0);  // Focal length en x
        double fy = camera_matrix.at<double>(1, 1);  // Focal length en y
        double cx = camera_matrix.at<double>(0, 2);  // Coordenada x del centro óptico
        double cy = camera_matrix.at<double>(1, 2);  // Coordenada y del centro óptico

        // Definimos el rango HSV para el color rosa que queremos detectar
        cv::Scalar lower_pink(140, 70, 70);
        cv::Scalar upper_pink(190, 255, 255);

        // Convertimos la imagen BGR a HSV para poder aplicar el filtro de color
        cv::Mat hsv_image;
        cv::cvtColor(color, hsv_image, cv::COLOR_BGR2HSV);

        // Creamos una máscara binaria donde los píxeles dentro del rango rosa serán blancos (255)
        cv::Mat mask;
        cv::inRange(hsv_image, lower_pink, upper_pink, mask);

        // Creamos una nube de puntos vacía con color
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
          
        // Definimos un factor de muestreo para reducir la cantidad de datos procesados
        int sampling_factor = 2;

        // Iteramos sobre cada pixel de la imagen con un salto de sampling_factor (para acelerar)
        for (int v = 0; v < depth.rows; v += sampling_factor) {
          for (int u = 0; u < depth.cols; u += sampling_factor) {

            // Obtenemos el valor de profundidad en la posición (v, u)
            uint16_t depth_val = depth.at<uint16_t>(v, u);

            // Si la profundidad es cero o el pixel no pertenece a la máscara rosa, lo ignoramos
            if (depth_val == 0 || mask.at<uchar>(v, u) == 0) continue;

            // Convertimos la profundidad de milímetros a metros
            float z = depth_val * 0.001f;

            // Creamos un punto 3D con coordenadas en el sistema de cámara
            pcl::PointXYZRGB point;
            point.z = z;
            point.x = (u - cx) * z / fx;
            point.y = (v - cy) * z / fy;

            // Obtenemos el color del pixel original y lo asignamos al punto
            const cv::Vec3b& color_pixel = color.at<cv::Vec3b>(v, u);
            point.r = color_pixel[2];  // OpenCV usa BGR, así que se reorganiza a RGB
            point.g = color_pixel[1];
            point.b = color_pixel[0];

            // Añadimos el punto a la nube
            cloud->points.push_back(point);
          }
        }

        // Configuramos los parámetros de la nube de puntos
        cloud->width = static_cast<uint32_t>(cloud->points.size());  // Cantidad de puntos
        cloud->height = 1;                                            // Nube de puntos 1D
        cloud->is_dense = false;                                      // Puede tener huecos

        // Copiamos la nube generada a la variable de salida
        out_pointcloud = *cloud;

        // Convertimos la nube PCL a un mensaje de ROS2 para visualizarla en RViz
        sensor_msgs::msg::PointCloud2 cloud_msg;
        pcl::toROSMsg(*cloud, cloud_msg);
        cloud_msg.header.frame_id = "map";  // Marco de referencia de la nube

        // Creamos un nodo y un publicador estático (solo se crea una vez)
        static auto node = rclcpp::Node::make_shared("pointcloud_publisher");
        static auto pointcloud_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>("point_cloud", 10);

        // Publicamos el mensaje de la nube de puntos
        pointcloud_pub->publish(cloud_msg);

        // Proyectamos los puntos 3D a una imagen 2D para visualización
        cv::Mat image_out = cv::Mat::zeros(color.size(), CV_8UC3);
        for (const auto& pt : cloud->points) {
          if (pt.z <= 0) continue;  // Ignoramos puntos inválidos

          // Convertimos el punto 3D a coordenadas de imagen
          int u = static_cast<int>(fx * pt.x / pt.z + cx);
          int v = static_cast<int>(fy * pt.y / pt.z + cy);

          // Verificamos que el punto proyectado esté dentro de la imagen
          if (u >= 0 && u < image_out.cols && v >= 0 && v < image_out.rows) {
            // Asignamos el color al pixel correspondiente
            image_out.at<cv::Vec3b>(v, u) = cv::Vec3b(pt.b, pt.g, pt.r);
          }
        }

        // Obtenemos el tamaño de la ventana de visualización de OpenCV
        cv::Rect window_rect = cv::getWindowImageRect("Practice 3");
        cv::Size window_size(window_rect.width, window_rect.height);

        // Redimensionamos la imagen de salida para que se ajuste a la ventana
        cv::Mat image_out_resized;
        cv::resize(image_out, image_out_resized, window_size);

        // Mostramos la imagen con la proyección de la nube
        cv::imshow("Practice 3", image_out_resized);

      } else {
        // Si no se ha calibrado la cámara, mostramos mensaje y la imagen sin cambios
        std::cout << "Aún no se ha realizado la calibración. Ejecuta el case 1 o presiona 'a' para cargarla.\n";
        cv::imshow("Practice 3", out_color);
      }
    }
  break;

  case 6:
    // Comprobamos que las imágenes de color y profundidad no estén vacías
    if (!color.empty() && !depth.empty()) {
      // Verificamos que la calibración intrínseca de la cámara ha sido realizada
      if (calibration_done) {
        // Obtenemos los parámetros intrínsecos de la cámara
        double fx = camera_matrix.at<double>(0, 0); // Focal length en X
        double fy = camera_matrix.at<double>(1, 1); // Focal length en Y
        double cx = camera_matrix.at<double>(0, 2); // Punto principal X (centro óptico)
        double cy = camera_matrix.at<double>(1, 2); // Punto principal Y

        // Creamos una nube de puntos RGB vacía
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);

        int sampling_factor = 2; // Factor de muestreo para reducir densidad de la nube

        // Recorremos las imágenes de profundidad a pasos de `sampling_factor`
        for (int v = 0; v < depth.rows; v += sampling_factor) {
          for (int u = 0; u < depth.cols; u += sampling_factor) {
            // Obtenemos el valor de profundidad (en milímetros)
            uint16_t depth_val = depth.at<uint16_t>(v, u);
            if (depth_val == 0) continue; // Ignorar píxeles sin profundidad válida

            // Convertimos profundidad a metros
            float z = depth_val * 0.001f;

            // Reconstruimos coordenadas 3D usando la ecuación de la cámara pinhole
            pcl::PointXYZRGB point;
            point.z = z;
            point.x = (u - cx) * z / fx;
            point.y = (v - cy) * z / fy;

            // Asignamos el color BGR al punto
            const cv::Vec3b& color_pixel = color.at<cv::Vec3b>(v, u);
            point.r = color_pixel[2];
            point.g = color_pixel[1];
            point.b = color_pixel[0];

            // Añadimos el punto a la nube
            cloud->points.push_back(point);
          }
        }

        // Ajustamos propiedades de la nube
        cloud->width = static_cast<uint32_t>(cloud->points.size());
        cloud->height = 1;
        cloud->is_dense = false;

        // --- Filtrado del plano más grande con RANSAC ---

        // Configuramos el segmentador RANSAC para buscar planos
        pcl::SACSegmentation<pcl::PointXYZRGB> seg;
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
        pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);

        seg.setOptimizeCoefficients(true);                     // Optimiza los coeficientes del modelo
        seg.setModelType(pcl::SACMODEL_PLANE);                 // Buscamos un plano
        seg.setMethodType(pcl::SAC_RANSAC);                    // Utiliza el método RANSAC
        seg.setDistanceThreshold(0.01);                        // Umbral de 1 cm para aceptar puntos en el plano

        seg.setInputCloud(cloud);
        seg.segment(*inliers, *coefficients);                  // Realiza la segmentación

        if (inliers->indices.size() == 0) {
          std::cout << "No se pudo detectar ningún plano en la nube.\n";
        } else {
          // Extraemos los puntos que NO están en el plano (lo eliminamos)
          pcl::ExtractIndices<pcl::PointXYZRGB> extract;
          extract.setInputCloud(cloud);
          extract.setIndices(inliers);
          extract.setNegative(true); // Elimina los inliers del plano, conserva los otros

          // Creamos una nueva nube filtrada sin el plano
          pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_filtered(new pcl::PointCloud<pcl::PointXYZRGB>);
          extract.filter(*cloud_filtered);

          // Reemplazamos la nube original por la filtrada
          cloud = cloud_filtered;
        }

        // --- Publicación de la nube filtrada en ROS 2 ---

        sensor_msgs::msg::PointCloud2 cloud_msg;
        pcl::toROSMsg(*cloud, cloud_msg);               // Convertimos de PCL a mensaje ROS
        cloud_msg.header.frame_id = "map";              // Establecemos frame de referencia

        static auto node = rclcpp::Node::make_shared("pointcloud_publisher");
        static auto pointcloud_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>(
          "point_cloud_filtered", 10);
        pointcloud_pub->publish(cloud_msg);             // Publicamos la nube en ROS 2

        // --- Proyección de la nube 3D filtrada de vuelta a una imagen 2D ---

        // Imagen de salida inicializada en negro
        cv::Mat image_out = cv::Mat::zeros(color.size(), CV_8UC3);

        // Buffer de profundidad para cada píxel de la imagen
        cv::Mat depth_buffer = cv::Mat::zeros(color.size(), CV_32FC1) + std::numeric_limits<float>::max();

        // Recorremos todos los puntos de la nube filtrada
        for (const auto& pt : cloud->points) {
          if (pt.z <= 0) continue; // Ignorar puntos no válidos

          // Proyectamos el punto 3D a coordenadas 2D usando la intrínseca
          int u = static_cast<int>(fx * pt.x / pt.z + cx);
          int v = static_cast<int>(fy * pt.y / pt.z + cy);

          // Si el punto proyectado cae dentro de la imagen
          if (u >= 0 && u < image_out.cols && v >= 0 && v < image_out.rows) {
            float& current_depth = depth_buffer.at<float>(v, u);
            if (pt.z < current_depth) {
              current_depth = pt.z;
              image_out.at<cv::Vec3b>(v, u) = cv::Vec3b(pt.b, pt.g, pt.r);
            }
          }
        }

        // Ajustamos la imagen al tamaño de la ventana y la mostramos
        cv::Rect window_rect = cv::getWindowImageRect("Practice 3");
        cv::Size window_size(window_rect.width, window_rect.height);

        cv::Mat image_out_resized;
        cv::resize(image_out, image_out_resized, window_size);

        cv::imshow("Practice 3", image_out_resized);

      } else {
        // Si no hay calibración, mostramos un mensaje de advertencia
        std::cout << "Aún no se ha realizado la calibración. Ejecuta el case 1 o presiona 'a' para cargarla.\n";
        cv::imshow("Practice 3", out_color); // Mostramos imagen por defecto
      }
    }
  break;

}
   
  cv::waitKey(3);

  return CVGroup(out_color, out_depth, out_disparity, out_left_rect, out_right_rect,
    out_left_raw, out_right_raw, out_pointcloud);
}

} // namespace computer_vision
