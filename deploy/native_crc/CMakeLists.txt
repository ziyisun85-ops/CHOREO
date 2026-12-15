cmake_minimum_required(VERSION 3.16)
project(choreo_crc C)
add_library(choreo_crc SHARED crc.c)
install(TARGETS choreo_crc RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
