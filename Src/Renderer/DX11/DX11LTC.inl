ComPtr<ID3D11Buffer> LTCBuffer;
bool LTCAreaFitted = false;
void DestroyLTC()
{
    LTCAreaFitted = false;
    LTCBuffer.Reset();
}
bool EnsureLTC(bool fitAreaLights = false)
{
    if (LTCBuffer && (!fitAreaLights || LTCAreaFitted))
    {
        return true;
    }
    const Evans::Renderer::LTCTable& table = GetLTCTable(fitAreaLights);
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(table);
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA data{};
    data.pSysMem = &table;
    ComPtr<ID3D11Buffer> buffer;
    const long status = Device->CreateBuffer(&desc, &data, buffer.GetAddressOf());
    if (SUCCEEDED(status))
    {
        LTCBuffer = std::move(buffer);
        LTCAreaFitted = fitAreaLights;
    }
    return SUCCEEDED(status) || Fail("DX11 could not create the LTC lookup");
}
