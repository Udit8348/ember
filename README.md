# Ember

Ember is a small C++20 inference engine and tool-calling harness built in milestones. The project follows the progression from linear algebra kernels to autoregressive models in [Deep Learning Systems](https://dlsyscourse.org/lectures/).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```
