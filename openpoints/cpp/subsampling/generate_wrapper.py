# 自动生成正确格式的wrapper.cpp（UTF-8 with BOM + CRLF换行）
import io

wrapper_code = r"""#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>
#include <string>
#include <iostream>
#include <vector>
using namespace std;

#include "cpp_utils/cloud/cloud.h"
#include "grid_subsampling/grid_subsampling.h"

static char module_docstring[] = "Pointcloud subsampling module";
static char compute_docstring[] = "Subsample pointcloud with grid voxelization";

static PyObject *grid_subsampling_compute(PyObject *self, PyObject *args, PyObject *keywds);

static PyMethodDef module_methods[] = {
    {
        "compute",
        (PyCFunction)grid_subsampling_compute,
        METH_VARARGS | METH_KEYWORDS,
        compute_docstring
    },
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "grid_subsampling",
    module_docstring,
    -1,
    module_methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit_grid_subsampling(void) {
    import_array();
    return PyModule_Create(&moduledef);
}

static PyObject *grid_subsampling_compute(PyObject *self, PyObject *args, PyObject *keywds) {
    PyObject *points_obj = NULL;
    PyObject *features_obj = NULL;
    PyObject *classes_obj = NULL;

    static char *kwlist[] = {"points", "features", "classes", "sampleDl", "method", "verbose", NULL};
    float sampleDl = 0.1f;
    const char *method_buffer = "barycenters";
    int verbose = 0;

    if (!PyArg_ParseTupleAndKeywords(args, keywds, "O|$OOfsi", kwlist,
                                     &points_obj, &features_obj, &classes_obj,
                                     &sampleDl, &method_buffer, &verbose)) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to parse arguments");
        return NULL;
    }

    string method(method_buffer);
    if (method != "barycenters" && method != "voxelcenters") {
        PyErr_SetString(PyExc_RuntimeError, "Method must be 'barycenters' or 'voxelcenters'");
        return NULL;
    }

    bool use_feature = (features_obj != NULL);
    bool use_classes = (classes_obj != NULL);

    PyArrayObject *points_array = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(points_obj, NPY_FLOAT32, NPY_ARRAY_IN_ARRAY)
    );
    PyArrayObject *features_array = NULL;
    PyArrayObject *classes_array = NULL;

    if (use_feature) {
        features_array = reinterpret_cast<PyArrayObject*>(
            PyArray_FROM_OTF(features_obj, NPY_FLOAT32, NPY_ARRAY_IN_ARRAY)
        );
    }
    if (use_classes) {
        classes_array = reinterpret_cast<PyArrayObject*>(
            PyArray_FROM_OTF(classes_obj, NPY_INT32, NPY_ARRAY_IN_ARRAY)
        );
    }

    if (!PyArray_Check(points_array)) {
        Py_XDECREF(points_array);
        Py_XDECREF(features_array);
        Py_XDECREF(classes_array);
        PyErr_SetString(PyExc_RuntimeError, "Points must be float32 NumPy array");
        return NULL;
    }
    if (use_feature && !PyArray_Check(features_array)) {
        Py_XDECREF(points_array);
        Py_XDECREF(features_array);
        Py_XDECREF(classes_array);
        PyErr_SetString(PyExc_RuntimeError, "Features must be float32 NumPy array");
        return NULL;
    }
    if (use_classes && !PyArray_Check(classes_array)) {
        Py_XDECREF(points_array);
        Py_XDECREF(features_array);
        Py_XDECREF(classes_array);
        PyErr_SetString(PyExc_RuntimeError, "Classes must be int32 NumPy array");
        return NULL;
    }

    npy_intp N = PyArray_DIM(points_array, 0);
    if (PyArray_NDIM(points_array) != 2 || PyArray_DIM(points_array, 1) != 3) {
        Py_XDECREF(points_array);
        Py_XDECREF(features_array);
        Py_XDECREF(classes_array);
        PyErr_SetString(PyExc_RuntimeError, "Points shape must be (N, 3)");
        return NULL;
    }

    int fdim = 0;
    if (use_feature) {
        if (PyArray_NDIM(features_array) != 2 || PyArray_DIM(features_array, 0) != N) {
            Py_XDECREF(points_array);
            Py_XDECREF(features_array);
            Py_XDECREF(classes_array);
            PyErr_SetString(PyExc_RuntimeError, "Features shape must be (N, d)");
            return NULL;
        }
        fdim = static_cast<int>(PyArray_DIM(features_array, 1));
    }

    int ldim = 1;
    if (use_classes) {
        if (PyArray_NDIM(classes_array) > 2 || PyArray_DIM(classes_array, 0) != N) {
            Py_XDECREF(points_array);
            Py_XDECREF(features_array);
            Py_XDECREF(classes_array);
            PyErr_SetString(PyExc_RuntimeError, "Classes shape must be (N,) or (N, d)");
            return NULL;
        }
        if (PyArray_NDIM(classes_array) == 2) {
            ldim = static_cast<int>(PyArray_DIM(classes_array, 1));
        }
    }

    vector<PointXYZ> original_points(
        static_cast<PointXYZ*>(PyArray_DATA(points_array)),
        static_cast<PointXYZ*>(PyArray_DATA(points_array)) + N
    );
    vector<float> original_features;
    vector<int> original_classes;

    if (use_feature) {
        original_features.assign(
            static_cast<float*>(PyArray_DATA(features_array)),
            static_cast<float*>(PyArray_DATA(features_array)) + N * fdim
        );
    }
    if (use_classes) {
        original_classes.assign(
            static_cast<int*>(PyArray_DATA(classes_array)),
            static_cast<int*>(PyArray_DATA(classes_array)) + N * ldim
        );
    }

    vector<PointXYZ> subsampled_points;
    vector<float> subsampled_features;
    vector<int> subsampled_classes;
    grid_subsampling(
        original_points, subsampled_points,
        original_features, subsampled_features,
        original_classes, subsampled_classes,
        sampleDl, verbose
    );

    if (subsampled_points.empty()) {
        PyErr_SetString(PyExc_RuntimeError, "No points generated after subsampling");
        return NULL;
    }

    npy_intp subsampled_N = static_cast<npy_intp>(subsampled_points.size());
    npy_intp point_dims[2] = {subsampled_N, 3};
    PyObject *res_points = PyArray_SimpleNew(2, point_dims, NPY_FLOAT32);
    memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(res_points)), subsampled_points.data(), subsampled_N * 3 * sizeof(float));

    PyObject *res_features = NULL;
    if (use_feature) {
        npy_intp feature_dims[2] = {subsampled_N, static_cast<npy_intp>(fdim)};
        res_features = PyArray_SimpleNew(2, feature_dims, NPY_FLOAT32);
        memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(res_features)), subsampled_features.data(), subsampled_N * fdim * sizeof(float));
    }

    PyObject *res_classes = NULL;
    if (use_classes) {
        npy_intp classes_dims[2] = {subsampled_N, static_cast<npy_intp>(ldim)};
        res_classes = PyArray_SimpleNew(2, classes_dims, NPY_INT32);
        memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(res_classes)), subsampled_classes.data(), subsampled_N * ldim * sizeof(int));
    }

    PyObject *ret = NULL;
    if (use_feature && use_classes) {
        ret = Py_BuildValue("NNN", res_points, res_features, res_classes);
    } else if (use_feature) {
        ret = Py_BuildValue("NN", res_points, res_features);
    } else if (use_classes) {
        ret = Py_BuildValue("NN", res_points, res_classes);
    } else {
        ret = Py_BuildValue("N", res_points);
    }

    Py_DECREF(points_array);
    Py_XDECREF(features_array);
    Py_XDECREF(classes_array);

    return ret;
}
"""

# 以UTF-8 with BOM + CRLF换行格式写入文件
with io.open("wrapper.cpp", "w", encoding="utf-8-sig", newline="\r\n") as f:
    f.write(wrapper_code)

print("wrapper.cpp生成成功！已自动设置为UTF-8 with BOM + CRLF格式")