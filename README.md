# SCAP CUDA with Rust

This project was done as part of the "Scalable Computing Systems and Applications in AI, Big Data and HPC" seminar at the University of Göttingen for the winter semester 2025(WiSe2526). The project is about the development of HPC applications using the programming language Rust with a focus on CUDA(Compute Unified Device Architecture) by NVIDIA. During this project we will look at different applications that can be done with Rust, evaluate their performance and try to answer if there is any reason to use it over more established languages like C, C++ or Fortran.

We will be using a GPU programming framework that is still in early development called [Rust-CUDA](https://github.com/Rust-GPU/Rust-CUDA). This framework allows us to execute CUDA kernel code in Rust and compiles that to PTX code as well as the use of existing CUDA libraries.

## more on CUDA in Rust

TODO

## Rust implementations

Below you find the Rust implementations of algorithms. In the next section you will find the implementations for the c++/cuda written implementations

### General Matrix Multiplication (GEMM)

Found in the folder "GeMM" is a project that implements multiple GEMM algorithms and benchmarks them against NVIDIA's cuBLAS library.

**Implementations**

- Naive GEMM: Each thread computes one output element 
- Tiled GEMM: Uses shared memory tiling for better performance (currently 16x16)
- cuBLAS: NVIDIA's optimized library


### Results of GEMM 
(Will be updated on improvement)


| Matrix Size | cuBLAS (ms) | gemm_naive (ms) | gemm_tiled (ms) |
| ----------- | ----------: | --------------: | --------------: |
| 32×32        | 0.0532 | 0.0654 | 0.0504 |
| 64×64        | 0.0491 | 0.0623 | 0.0630 |
| 128×128      | 0.0997 | 0.0917 | 0.0663 |
| 256×256      | 0.0550 | 0.1915 | 0.0923 |
| 512×512      | 0.0787 | 0.6255 | 0.3225 |
| 1024×1024    | 0.2443 | 5.9954 | 2.6239 |
| 2048×2048    | 1.5254 | 46.4269 | 22.9055 |
| 4096×4096    | 11.6251 | 374.4440 | 190.7593 |
| 8192×8192    | 70.6638 | 2938.9790 | 1538.7810 |

## C++/CUDA implementations

TODO

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
