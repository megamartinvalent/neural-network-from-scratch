using System;

namespace blahblah
{
    internal class Program
    {
        static Random rnd = new Random(1);
        static double RANDOM()
        {
            return rnd.NextDouble() * 2 - 1;
        }
        public static double Sigmoid(double x)
        {
            return 1.0 / (1.0 + Math.Exp(-x));
        }
        public static double SigmoidDeriv(double x)
        {
            return x * (1 - x);
        }
        static void Main(string[] args)
        {

            double[,] TrainingData = // XOR
            {
                {0,0},{0,1},{1,0},{1,1},
            };

            double[] TrainingExpected =
            {
                0,1,1,0
            };

            double[,] IHweight =
            {
                {RANDOM(), RANDOM()},
                {RANDOM(), RANDOM()},
                {RANDOM(), RANDOM()}
            };

            double[] HOweight =
            {
                RANDOM(),
                RANDOM(),
                RANDOM()
            };

            double[] Hbias =
            {
                RANDOM(),
                RANDOM(),
                RANDOM()
            };

            double OutputBias = RANDOM();
            double learningRate = 0.1;

            double[] HiddenOutput = new double[3];

            for (int loop = 0; loop < 100000; loop++) //training
            {
                double totalLoss = 0;

                for (int sample = 0; sample < TrainingData.GetLength(0); sample++)
                {
                    double i1 = TrainingData[sample, 0];
                    double i2 = TrainingData[sample, 1];

                    for (int h = 0; h < 3; h++)
                    {
                        double NodeSum = i1 * IHweight[h, 0] + i2 * IHweight[h, 1] + Hbias[h];
                        HiddenOutput[h] = Sigmoid(NodeSum);
                    }

                    double OutputSum = OutputBias;

                    for (int h = 0; h < 3; h++)
                    {
                        OutputSum += HiddenOutput[h] * HOweight[h];
                    }

                    double Prediction = Sigmoid(OutputSum);
                    double error = Prediction - TrainingExpected[sample];
                    double loss = error * error;
                    double OutputDelta = error * SigmoidDeriv(Prediction);

                    totalLoss += loss;

                    double[] OldHOweight = new double[3];

                    for (int h = 0; h < 3; h++)
                    {
                        OldHOweight[h] = HOweight[h];
                    }

                    double[] HiddenDelta = new double[3];

                    for (int h = 0; h < 3; h++)
                    {
                        HiddenDelta[h] = OutputDelta * OldHOweight[h] * SigmoidDeriv(HiddenOutput[h]);
                    }

                    for (int h = 0; h < 3; h++)
                    {
                        HOweight[h] -= learningRate * HiddenOutput[h] * OutputDelta;
                    }

                    OutputBias -= learningRate * OutputDelta;

                    for (int h = 0; h < 3; h++)
                    {
                        IHweight[h, 0] -= learningRate * i1 * HiddenDelta[h];
                        IHweight[h, 1] -= learningRate * i2 * HiddenDelta[h];

                        Hbias[h] -= learningRate * HiddenDelta[h];
                    }
                }

                if (loop % 10000 == 0)
                {
                    Console.WriteLine( "Epoch: " + loop + " Loss: " + totalLoss);
                }
            }




            // ============================
            // TESTING
            // ============================


            while (true)
            {

                Console.WriteLine();
                Console.WriteLine("Enter two values (example: 1 0) or exit");


                string input = Console.ReadLine();


                if (input == "exit")
                    break;



                string[] values = input.Split(' ');


                double i1 = Convert.ToDouble(values[0]);
                double i2 = Convert.ToDouble(values[1]);



                // Hidden layer

                for (int h = 0; h < 3; h++)
                {

                    double NodeSum =
                        i1 * IHweight[h, 0] +
                        i2 * IHweight[h, 1] +
                        Hbias[h];


                    HiddenOutput[h] = Sigmoid(NodeSum);

                }



                // Output layer

                double OutputSum = OutputBias;


                for (int h = 0; h < 3; h++)
                {
                    OutputSum += HiddenOutput[h] * HOweight[h];
                }



                double Prediction = Sigmoid(OutputSum);



                Console.WriteLine();

                Console.WriteLine(
                    "Raw output: " + Prediction
                );


                if (Prediction >= 0.5)
                {
                    Console.WriteLine("Prediction: 1");
                    Console.WriteLine(
                        "Confidence: " +
                        (Prediction * 100) + "%"
                    );
                }
                else
                {
                    Console.WriteLine("Prediction: 0");
                    Console.WriteLine(
                        "Confidence: " +
                        ((1 - Prediction) * 100) + "%"
                    );
                }

            }

        }
    }
}