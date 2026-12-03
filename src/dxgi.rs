//! WDDM adapter LUIDs to PCI bus, device and function, so PDH counters join NVML devices.

use windows::Wdk::Graphics::Direct3D::{
    D3DKMT_ADAPTERADDRESS, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID,
    D3DKMT_QUERYADAPTERINFO, D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
    KMTQAITYPE_ADAPTERADDRESS,
};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

pub struct Adapter {
    pub luid: u64,
    pub vendor_id: u32,
    /// (bus, device, function); the PCI domain is not exposed.
    pub address: Option<(u32, u32, u32)>,
}

fn pci_address(luid: LUID) -> Option<(u32, u32, u32)> {
    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: luid,
        hAdapter: 0,
    };
    // SAFETY: open is a valid in/out struct; the adapter is closed below.
    unsafe {
        if D3DKMTOpenAdapterFromLuid(&mut open).is_err() {
            return None;
        }
        let mut address = D3DKMT_ADAPTERADDRESS::default();
        let mut query = D3DKMT_QUERYADAPTERINFO {
            hAdapter: open.hAdapter,
            Type: KMTQAITYPE_ADAPTERADDRESS,
            pPrivateDriverData: (&raw mut address).cast(),
            PrivateDriverDataSize: size_of::<D3DKMT_ADAPTERADDRESS>() as u32,
        };
        let ok = D3DKMTQueryAdapterInfo(&mut query).is_ok();
        let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
            hAdapter: open.hAdapter,
        });
        ok.then_some((
            address.BusNumber,
            address.DeviceNumber,
            address.FunctionNumber,
        ))
    }
}

pub fn adapters() -> Vec<Adapter> {
    let mut out = Vec::new();
    // SAFETY: COM calls on interfaces the windows crate reference-counts.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return out;
        };
        let mut i = 0;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            if let Ok(desc) = adapter.GetDesc1() {
                let l = desc.AdapterLuid;
                out.push(Adapter {
                    luid: (u64::from(l.HighPart as u32) << 32) | u64::from(l.LowPart),
                    vendor_id: desc.VendorId,
                    address: pci_address(l),
                });
            }
            i += 1;
        }
    }
    out
}
