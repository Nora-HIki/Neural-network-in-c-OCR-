#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
// utils
float myrandom(float min, float max)
{
  return min + ((float)rand() / (float)RAND_MAX) * (max - min);
}

int image_size = 0;
int curr_img_no = 0;
float *X;
uint8_t *Y;
int no_of_layers;
int epochs = 20;
int batch_size = 100;
//

void newimageloader(float *X, FILE *f, int *curr_img_no, int image_size)
{
  uint8_t *temp = malloc((size_t)image_size);
  if (!temp)
  {
    perror("malloc");
    return;
  }

  size_t got = fread(temp, 1, (size_t)image_size, f);
  if (got != (size_t)image_size)
  {
    fprintf(stderr, "newimageloader: expected %d bytes, got %zu\n", image_size, got);
    free(temp);
    return;
  }

  for (int i = 0; i < image_size; i++)
  {
    X[i] = ((float)temp[i] / 255.0f - 0.1307f) / 0.3081f;
  }

  free(temp);
  (*curr_img_no)++;
}

void labelloader(uint8_t *Y, FILE *l, int no_of_labels)
{
  size_t got = fread(Y, 1, (size_t)no_of_labels, l);
  if (got != (size_t)no_of_labels)
  {
    fprintf(stderr, "labelloader: expected %d labels, got %zu\n", no_of_labels, got);
  }
}

typedef struct
{
  float *input;
  int neurons;
  int index;
  float *weights;
  float *biases;
  float *output;
  float *preact;
} layers;

void init_layers(layers *layer_list, int no_of_layers)
{
  for (int l = 0; l < no_of_layers; l++)
  {
    // setting of random scale
    float scale;
    if (l == 0)
      scale = sqrtf(2.0f / (float)image_size); // He init for ReLU
    else
      scale = sqrtf(2.0f / (float)layer_list[l - 1].neurons);
    //
    if (l == 0)
    {
      layer_list[l].weights = malloc(layer_list[l].neurons * image_size * sizeof(float));
      if (!layer_list[l].weights)
      {
        perror("malloc");
        exit(1);
      }
      layer_list[l].biases = malloc(layer_list[l].neurons * sizeof(float));
      if (!layer_list[l].biases)
      {
        perror("malloc");
        exit(1);
      }
      layer_list[l].output = malloc(layer_list[l].neurons * sizeof(float));
      if (!layer_list[l].output)
      {
        perror("malloc");
        exit(1);
      }
      layer_list[l].preact = malloc(layer_list[l].neurons * sizeof(float));
      if (!layer_list[l].preact)
      {
        perror("malloc");
        exit(1);
      }

      for (int i = 0; i < layer_list[l].neurons; i++)
      {
        layer_list[l].biases[i] = 0.0f;
        for (int j = 0; j < image_size; j++)
        {
          layer_list[l].weights[i * image_size + j] = myrandom(-scale, scale);
        }
      }
    }
    if (l != 0)
    {
      layer_list[l].weights = malloc(layer_list[l].neurons * layer_list[l - 1].neurons * sizeof(float));
      if (!layer_list[l].weights)
      {
        perror("malloc");
        exit(1);
      }
      layer_list[l].biases = malloc(layer_list[l].neurons * sizeof(float));
      if (!layer_list[l].biases)
      {
        perror("malloc");
        exit(1);
      }
      layer_list[l].output = malloc(layer_list[l].neurons * sizeof(float));
      if (!layer_list[l].output)
      {
        perror("malloc");
        exit(1);
      }
      layer_list[l].preact = malloc(layer_list[l].neurons * sizeof(float));
      if (!layer_list[l].preact)
      {
        perror("malloc");
        exit(1);
      }

      for (int i = 0; i < layer_list[l].neurons; i++)
      {
        layer_list[l].biases[i] = 0.0f;
        for (int j = 0; j < layer_list[l - 1].neurons; j++)
        {
          layer_list[l].weights[i * layer_list[l - 1].neurons + j] = myrandom(-scale, scale);
        }
      }
    }
  }
}

void relu(layers *thelayer)
{
  for (int i = 0; i < thelayer->neurons; i++)
  {
    thelayer->output[i] = fmaxf(thelayer->output[i], 0.0f);
  }
}

void softmax(layers *thelayer)
{
  float max = thelayer->output[0];
  float sum = 0.0f;
  for (int i = 0; i < thelayer->neurons; i++)
  {
    max = fmaxf(thelayer->output[i], max);
  }
  for (int i = 0; i < thelayer->neurons; i++)
  {
    thelayer->output[i] = expf(thelayer->output[i] - max);
    sum += thelayer->output[i];
  }
  if (sum <= 0.0f)
  {
    sum = 1e-12f;
  }
  for (int i = 0; i < thelayer->neurons; i++)
  {
    thelayer->output[i] /= sum;
  }
}

void forward_pass(layers *layer_list, int no_of_layers)
{
  for (int l = 0; l < no_of_layers; l++)
  {
    if (l != 0)
    {
      for (int i = 0; i < layer_list[l].neurons; i++)
      {
        float sum = 0.0f;
        for (int j = 0; j < layer_list[l - 1].neurons; j++)
        {
          sum += layer_list[l].input[j] * layer_list[l].weights[i * (layer_list[l - 1].neurons) + j];
        }
        layer_list[l].output[i] = sum + layer_list[l].biases[i];
      }
    }

    else if (l == 0)
    {
      for (int i = 0; i < layer_list[l].neurons; i++)
      {
        float sum = 0.0f;
        for (int j = 0; j < image_size; j++)
        {
          sum += layer_list[l].input[j] * layer_list[l].weights[i * image_size + j];
        }
        layer_list[l].output[i] = sum + layer_list[l].biases[i];
      }
    }

    for (int p = 0; p < layer_list[l].neurons; p++)
    {
      layer_list[l].preact[p] = layer_list[l].output[p];
    }

    if (l != no_of_layers - 1)
    {
      relu(&layer_list[l]);
    }
    else
    {
      softmax(&layer_list[l]);
    }
  }
}

float loss_calc(layers *layer_list, int no_of_layers, uint8_t *Y, int *target_index)
{
  float loss = 0.0f;
  (*target_index) = Y[curr_img_no - 1];
  float p = layer_list[no_of_layers - 1].output[(*target_index)];
  if (p < 1e-12f)
  {
    p = 1e-12f;
  }
  loss = (-1) * log(p);
  return loss;
}

void update(float *dldb3, float *dldb2, float *dldb1, float *dzdw3, float *dzdw2, float *dzdw1, layers *layer_list)
{
  float lr = 0.1f;
  // layer 3
  for (int n = 0; n < layer_list[2].neurons; n++)
  {
    layer_list[2].biases[n] -= lr * dldb3[n];
  }
  for (int i = 0; i < layer_list[2].neurons; i++)
  {
    for (int j = 0; j < layer_list[1].neurons; j++)
    {
      layer_list[2].weights[i * layer_list[1].neurons + j] -= lr * dzdw3[i * layer_list[1].neurons + j];
    }
  }
  // layer 2
  for (int n = 0; n < layer_list[1].neurons; n++)
  {
    layer_list[1].biases[n] -= lr * dldb2[n];
  }
  for (int i = 0; i < layer_list[1].neurons; i++)
  {
    for (int j = 0; j < layer_list[0].neurons; j++)
    {
      layer_list[1].weights[i * layer_list[0].neurons + j] -= lr * dzdw2[i * layer_list[0].neurons + j];
    }
  }
  // layer 1
  for (int n = 0; n < layer_list[0].neurons; n++)
  {
    layer_list[0].biases[n] -= lr * dldb1[n];
  }
  for (int i = 0; i < layer_list[0].neurons; i++)
  {
    for (int j = 0; j < image_size; j++)
    {
      layer_list[0].weights[i * image_size + j] -= lr * dzdw1[i * image_size + j];
    }
  }
}

void cleargrads(layers *layer_list, float *dldz3, float *dldz2, float *dldz1, float *dzdw3, float *dzdw2, float *dzdw1, float *dldb3, float *dldb2, float *dldb1)
{
  for (int i = 0; i < layer_list[2].neurons; i++)
  {
    dldz3[i] = 0.0f;
    dldb3[i] = 0.0f;
  }
  for (int i = 0; i < layer_list[1].neurons; i++)
  {
    dldz2[i] = 0.0f;
    dldb2[i] = 0.0f;
  }
  for (int i = 0; i < layer_list[0].neurons; i++)
  {
    dldz1[i] = 0.0f;
    dldb1[i] = 0.0f;
  }
  for (int i = 0; i < layer_list[2].neurons; i++)
  {
    for (int j = 0; j < layer_list[1].neurons; j++)
    {
      dzdw3[i * layer_list[1].neurons + j] = 0.0f;
    }
  }
  for (int i = 0; i < layer_list[1].neurons; i++)
  {
    for (int j = 0; j < layer_list[0].neurons; j++)
    {
      dzdw2[i * layer_list[0].neurons + j] = 0.0f;
    }
  }
  for (int i = 0; i < layer_list[0].neurons; i++)
  {
    for (int j = 0; j < image_size; j++)
    {
      dzdw1[i * image_size + j] = 0.0f;
    }
  }
}

void backward_pass(layers *layer_list, int target_index, int currcycle, int totalcyles, float *dldz3, float *dldz2, float *dldz1, float *dzdw3, float *dzdw2, float *dzdw1, float *dldb3, float *dldb2, float *dldb1)
{

  if (currcycle == 0)
  {
    cleargrads(layer_list, dldz3, dldz2, dldz1, dzdw3, dzdw2, dzdw1, dldb3, dldb2, dldb1);
  }

  float dldz2temp[layer_list[1].neurons];
  float dldz1temp[layer_list[0].neurons];
  float dzdw3temp[layer_list[1].neurons * layer_list[2].neurons];
  float dzdw2temp[layer_list[0].neurons * layer_list[1].neurons];
  float dzdw1temp[image_size * layer_list[0].neurons];
  memset(dldz2temp, 0, sizeof(dldz2temp));
  memset(dldz1temp, 0, sizeof(dldz1temp));
  memset(dzdw3temp, 0, sizeof(dzdw3temp));
  memset(dzdw2temp, 0, sizeof(dzdw2temp));
  memset(dzdw1temp, 0, sizeof(dzdw1temp));
  // for dldz3

  for (int j = 0; j < layer_list[2].neurons; j++)
  {
    if (j == target_index)
    {
      dldz3[j] += layer_list[2].output[j] - 1.0f;
    }
    else
    {
      dldz3[j] += layer_list[2].output[j];
    }
  }
  // for dldz2 is just weights of layer 3 * dldz
  for (int p = 0; p < layer_list[1].neurons; p++)
  {
    float sum = 0.0f;
    for (int o = 0; o < layer_list[2].neurons; o++)
    {
      sum += layer_list[2].weights[o * layer_list[1].neurons + p] * dldz3[o];
    }
    dldz2temp[p] += sum;
    // drelu
    if (layer_list[1].preact[p] <= 0)
    {
      dldz2temp[p] *= 0;
      dldz2[p] += dldz2temp[p];
    }
    else
    {
      dldz2temp[p] *= 1;
      dldz2[p] += dldz2temp[p];
    }
    //
  }
  // for dldz1 is just weights of layer 2 * dldz2
  for (int p = 0; p < layer_list[0].neurons; p++)
  {
    float sum = 0.0f;
    for (int o = 0; o < layer_list[1].neurons; o++)
    {
      sum += layer_list[1].weights[o * layer_list[0].neurons + p] * dldz2[o];
    }
    dldz1temp[p] += sum;
    // drelu
    if (layer_list[0].preact[p] <= 0)
    {
      dldz1temp[p] *= 0;
      dldz1[p] += dldz1temp[p];
    }
    else
    {
      dldz1temp[p] *= 1;
      dldz1[p] += dldz1temp[p];
    }
    //
  }

  // weights
  // dzdw3
  for (int k = 0; k < layer_list[2].neurons; k++)
  {
    for (int l = 0; l < layer_list[1].neurons; l++)
    {
      dzdw3temp[k * layer_list[1].neurons + l] = layer_list[2].input[l];
      dzdw3temp[k * layer_list[1].neurons + l] *= dldz3[k];
      dzdw3[k * layer_list[1].neurons + l] += dzdw3temp[k * layer_list[1].neurons + l];
    }
  }
  // dzdw2
  for (int k = 0; k < layer_list[1].neurons; k++)
  {
    for (int l = 0; l < layer_list[0].neurons; l++)
    {
      dzdw2temp[k * layer_list[0].neurons + l] = layer_list[1].input[l];
      dzdw2temp[k * layer_list[0].neurons + l] *= dldz2[k];
      dzdw2[k * layer_list[0].neurons + l] += dzdw2temp[k * layer_list[0].neurons + l];
    }
  }
  // dzdw1
  for (int k = 0; k < layer_list[0].neurons; k++)
  {
    for (int l = 0; l < image_size; l++)
    {
      dzdw1temp[k * image_size + l] = layer_list[0].input[l];
      dzdw1temp[k * image_size + l] *= dldz1[k];
      dzdw1[k * image_size + l] += dzdw1temp[k * image_size + l];
    }
  }
  // biases is exactly the dldz of that layer lol
  for (int k = 0; k < layer_list[2].neurons; k++)
  {
    dldb3[k] += dldz3[k];
  }
  for (int k = 0; k < layer_list[1].neurons; k++)
  {
    dldb2[k] += dldz2[k];
  }
  for (int k = 0; k < layer_list[0].neurons; k++)
  {
    dldb1[k] += dldz1[k];
  }
  /// avg of gradiantessssss
  if (currcycle == totalcyles - 1)
  {
    for (int i = 0; i < layer_list[2].neurons; i++)
    {
      dldz3[i] /= (float)batch_size;
      dldb3[i] /= (float)batch_size;
    }
    for (int i = 0; i < layer_list[1].neurons; i++)
    {
      dldz2[i] /= (float)batch_size;
      dldb2[i] /= (float)batch_size;
    }
    for (int i = 0; i < layer_list[0].neurons; i++)
    {
      dldz1[i] /= (float)batch_size;
      dldb1[i] /= (float)batch_size;
    }
    for (int i = 0; i < layer_list[2].neurons; i++)
    {
      for (int j = 0; j < layer_list[1].neurons; j++)
      {
        dzdw3[i * layer_list[1].neurons + j] /= (float)batch_size;
      }
    }
    for (int i = 0; i < layer_list[1].neurons; i++)
    {
      for (int j = 0; j < layer_list[0].neurons; j++)
      {
        dzdw2[i * layer_list[0].neurons + j] /= (float)batch_size;
      }
    }
    for (int i = 0; i < layer_list[0].neurons; i++)
    {
      for (int j = 0; j < image_size; j++)
      {
        dzdw1[i * image_size + j] /= (float)batch_size;
      }
    }
  }
  if (currcycle == totalcyles - 1)
  {
    update(dldb3, dldb2, dldb1, dzdw3, dzdw2, dzdw1, layer_list);
    cleargrads(layer_list, dldz3, dldz2, dldz1, dzdw3, dzdw2, dzdw1, dldb3, dldb2, dldb1);
  }
}

int main()
{

  srand(time(NULL));

  FILE *f = fopen("train-images-idx3-ubyte", "rb");
  FILE *l = fopen("train-labels-idx1-ubyte", "rb");
  if (!f || !l)
  {
    perror("fopen");
    return 1;
  }
  uint32_t magic_no_labels, no_of_labels;
  fread(&magic_no_labels, sizeof(uint32_t), 1, l);
  fread(&no_of_labels, sizeof(uint32_t), 1, l);

  uint32_t magic_no, no_of_images, rows, cols;
  fread(&magic_no, sizeof(uint32_t), 1, f);
  fread(&no_of_images, sizeof(uint32_t), 1, f);
  fread(&rows, sizeof(uint32_t), 1, f);
  fread(&cols, sizeof(uint32_t), 1, f);

  magic_no = __builtin_bswap32(magic_no);
  no_of_images = __builtin_bswap32(no_of_images);
  rows = __builtin_bswap32(rows);
  cols = __builtin_bswap32(cols);
  magic_no_labels = __builtin_bswap32(magic_no_labels);
  no_of_labels = __builtin_bswap32(no_of_labels);
  image_size = rows * cols;

  X = malloc(image_size * sizeof(float));
  Y = malloc(no_of_labels * sizeof(uint8_t));
  fseek(f, 16, SEEK_SET); // skip image header
  fseek(l, 8, SEEK_SET);  // skip label header
  labelloader(Y, l, no_of_labels);

  layers layer_list[3];
  layer_list[0].neurons = 256;
  layer_list[0].index = 0;
  layer_list[1].neurons = 128;
  layer_list[1].index = 1;
  layer_list[2].neurons = 10;
  layer_list[2].index = 2;
  no_of_layers = 3;
  init_layers(layer_list, no_of_layers);
  layer_list[0].input = X;
  layer_list[1].input = layer_list[0].output;
  layer_list[2].input = layer_list[1].output;

  float dldz3[layer_list[2].neurons];
  float dldz2[layer_list[1].neurons];
  float dldz1[layer_list[0].neurons];
  float dzdw3[layer_list[1].neurons * layer_list[2].neurons];
  float dzdw2[layer_list[0].neurons * layer_list[1].neurons];
  float dzdw1[image_size * layer_list[0].neurons];
  float dldb3[layer_list[2].neurons];
  float dldb2[layer_list[1].neurons];
  float dldb1[layer_list[0].neurons];

  int how_many_batches = no_of_images / batch_size;
  for (int j = 0; j < epochs; j++)
  {
    fseek(f, 16, SEEK_SET);
    curr_img_no = 0;
    float loss[batch_size];
    float lossum = 0.0f;
    for (int k = 0; k < how_many_batches; k++)
    {
      lossum = 0.0f;
      for (int i = 0; i < batch_size; i++)
      {
        int target_index;
        newimageloader(layer_list[0].input, f, &curr_img_no, image_size);
        forward_pass(layer_list, no_of_layers);
        loss[i] = loss_calc(layer_list, no_of_layers, Y, &target_index);
        lossum += loss[i];
        backward_pass(layer_list, target_index, i, batch_size, dldz3, dldz2, dldz1, dzdw3, dzdw2, dzdw1, dldb3, dldb2, dldb1); // updates are inside backpass
      }
      printf("epoch:%d \n batchno:%d\n avgloss:%f\n", j, k, lossum / batch_size);
    }
  }

  fclose(f);
  fclose(l);
  free(X);
  free(Y);
  for (int l = 0; l < no_of_layers; l++)
  {
    free(layer_list[l].weights);
    free(layer_list[l].biases);
    free(layer_list[l].output);
    free(layer_list[l].preact);
  }

  return 0;
}
