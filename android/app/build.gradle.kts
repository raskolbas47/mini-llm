plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "minillm.app"
    compileSdk = 36
    ndkVersion = "30.0.16248370" // only used to strip onnxruntime's native libraries

    defaultConfig {
        applicationId = "minillm.app"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        debug {
            ndk { abiFilters += listOf("arm64-v8a", "x86_64") } // x86_64 for the emulator
        }
        release {
            ndk { abiFilters += listOf("arm64-v8a") } // phones
            isMinifyEnabled = false
            // Debug key so the release APK installs without a keystore; replace for publishing.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }

    // The model is memory-mapped from a copy in filesDir; keep it uncompressed in the APK.
    androidResources { noCompress += listOf("onnx") }
}

dependencies {
    implementation(project(":llm-core"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}
