# Deployment

![A visitor reaches CloudFront over HTTPS, which forwards to one EC2 server running the website, Patram and the trust checks](images/deployment.svg)

The live website runs on one Amazon EC2 server behind CloudFront. [`deploy/aws.yaml`](../deploy/aws.yaml) creates all of it.

## Choose a server

| Server | New uploads | Same setup as the published results? |
|---|---|---|
| `g4dn` (NVIDIA T4) | About a minute a page | Yes: 4-bit text decoder, half precision elsewhere |
| `m7i` (no GPU) | About 4 minutes a page on `m7i.4xlarge` | No: full-size weights on the processor |
| Any small server, `app.py --saved` | Sample invoices only, from saved Patram replies | Yes, for those samples |

We measured accuracy on the GPU setup only. The upload page says so when there is no GPU. On the live server without a GPU, two new synthetic invoices, one clean and one photocopied, were read in 4 minutes 15 seconds and 4 minutes 26 seconds, with all 22 fields right. That shows the site works. It is not an accuracy result.

## What the template sets up

1. A server that only CloudFront can reach. There is no SSH port; administration goes through AWS Session Manager.
2. A Hugging Face token read from an encrypted Parameter Store entry, so it is never in the template or the code.
3. The frozen gates, rebuilt from the saved replies. Setup stops if any released decision does not match.
4. A shutdown timer that starts first, so a failed setup cannot keep running up a bill.
5. A CloudFront address with HTTPS.

## Steps

1. Accept the conditions on the [Patram 1.5 model page](https://huggingface.co/bharatgenai/Patram1.5-7B) and create a read-only token.
2. Save the token as a SecureString called `/patram/hf-token` in Parameter Store.
3. Create the stack with your VPC, a public subnet and the CloudFront prefix list for your Region.
4. Open the `Website` address from the stack outputs once the model has loaded.

Delete the stack when you finish. A stopped server still costs money for its disk and address.

## Run it without AWS

`python app.py --saved` needs no GPU and no account. [Try-Your-Documents.ipynb](../notebooks/Try-Your-Documents.ipynb) reads your own files on Kaggle's free GPUs. For your own GPU machine, see [GPU_SETUP.md](../GPU_SETUP.md).
